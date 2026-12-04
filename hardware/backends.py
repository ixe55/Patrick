"""
Two interchangeable backends for PatrickRealEnv:
  HardwareBackend : Pi 5 camera thread + GPIO hardware-PWM servos, wall-clock 50 Hz.
  TwinBackend     : MuJoCo 'digital twin' rendered through the SAME vision tracker, with
                    deliberately different physics -> tests the whole fine-tuning loop off-robot.
Both expose: command(angles) / tick() -> xy|None / hold(seconds) / pause() / resume() /
             place_ball() / close()
"""
import time, threading
from collections import deque
import numpy as np
import paths  # noqa: F401

CTRL_DT = 0.02


class HardwareBackend:
    def __init__(self, conf):
        import config
        from pwm_servo import Servos
        from camera import VisionThread
        self.servos = Servos(**conf["servos"])
        self.vision = VisionThread(config.vision_cfg(conf))
        self.t_next = time.perf_counter()
        self._keeper = None

    def command(self, angles):
        self.servos.write(angles)

    def tick(self):
        """Wait for the next 50 Hz tick, return the latest fresh measurement (or None)."""
        self.t_next += CTRL_DT
        now = time.perf_counter()
        if self.t_next > now:
            time.sleep(self.t_next - now)
        else:
            self.t_next = now                     # overran (e.g. after a PPO update): resync
        xy, t_cap, _ = self.vision.latest()
        if xy is None or time.perf_counter() - t_cap > 0.06:
            return None
        return np.array(xy)

    def hold(self, seconds):
        end = time.perf_counter() + seconds
        while time.perf_counter() < end:
            self.tick()

    # --- keep the ball safe on the plate while PPO updates (runs a PD in a thread) ---
    def pause(self):
        self._stop = False
        def keep():
            v, prev = np.zeros(2), None
            while not self._stop:
                xy, _, _ = self.vision.latest()
                if xy is not None:
                    if prev is not None:
                        v = 0.5 * v + 0.5 * (xy - prev) / CTRL_DT
                    prev = xy
                    tilt = 4.0 * (0 - xy) - 1.4 * v
                    self.servos.write(-tilt / 0.295)
                time.sleep(CTRL_DT)
            self.servos.level()
        self._keeper = threading.Thread(target=keep, daemon=True); self._keeper.start()

    def resume(self):
        if self._keeper is not None:
            self._stop = True; self._keeper.join(timeout=1); self._keeper = None
        self.t_next = time.perf_counter()

    def place_ball(self):
        self.servos.level()
        print("\a\n>>> Ball off the plate. Put it back near the centre (waiting)...", flush=True)
        seen = 0
        while seen < 25:                          # 0.5 s of continuous detection
            seen = seen + 1 if self.tick() is not None else 0
        print(">>> got it, continuing", flush=True)

    def close(self):
        self.resume(); self.servos.level(); time.sleep(0.3); self.vision.stop()


class TwinBackend:
    """MuJoCo + rendering + the real tracker. `mismatch` makes it differ from the training sim."""

    def __init__(self, mismatch=None, seed=0, ball="orange", render=True, vision_noise_mm=1.2):
        import os
        os.environ.setdefault("MUJOCO_GL", "egl")
        import mujoco, cv2
        from patrick_mj import Patrick, PHYS
        from tracker import VisionConfig, PlateBallTracker, calibrate_orientation
        self.cv2, self.mujoco = cv2, mujoco
        mm = dict(servo_s_per_60=0.11, extra_latency=0, friction=0.6, trim_deg=(0, 0), horn_mm=15.0)
        mm.update(mismatch or {})
        self.mm = mm
        self.rng = np.random.default_rng(seed)
        self.sim = Patrick(dt=0.002, bouncy=False, cad={"H_HORN": mm["horn_mm"]},
                           phys=dict(servo_speed=np.radians(60) / mm["servo_s_per_60"]))
        self.sim.model.pair_friction[0, :2] = mm["friction"]
        self.render, self.noise = render, vision_noise_mm / 1000
        self.target = np.zeros(2)
        self.buf = deque(maxlen=1 + mm["extra_latency"])
        self.trim = np.radians(mm["trim_deg"])
        if not render:                            # fast mode: vision replaced by its measured error model
            self.place_ball(); return
        if ball == "white":
            self.sim.model.geom_rgba[self.sim.ball_geom] = [0.96, 0.96, 0.94, 1]
        self.W, self.H = 768, 432
        self.r = mujoco.Renderer(self.sim.model, self.H, self.W)
        self.cfg = VisionConfig(width=self.W, height=self.H, ball=ball)
        # orientation calibration exactly like calibrate.py does on the robot
        self.sim.reset(ball_xy=(5, 5)); shots = []
        tmp = PlateBallTracker(self.cfg)
        for tgt in ([30, 0], [-30, 0], [0, 30], [0, -30]):
            self.sim.step_servo(np.radians(tgt), 0.5)
            shots.append(tmp._find_plate_corners(cv2.cvtColor(self._frame(), cv2.COLOR_BGR2GRAY)))
        calibrate_orientation(self.cfg, *shots)
        self.trk = PlateBallTracker(self.cfg)
        self.place_ball()

    def _frame(self):
        cv2 = self.cv2
        self.r.update_scene(self.sim.data, "overhead")
        bgr = cv2.cvtColor(self.r.render(), cv2.COLOR_RGB2BGR).astype(np.float32)
        bgr = cv2.GaussianBlur(bgr, (3, 3), 0.7) + self.rng.normal(0, 4.0, bgr.shape)
        return np.clip(bgr, 0, 255).astype(np.uint8)

    def command(self, angles):
        self.target = np.asarray(angles, float) + self.trim

    def tick(self):
        self.sim.step_servo(self.target, CTRL_DT)
        if self.render:
            xy = self.trk.process(self._frame(), CTRL_DT)
        else:
            bp = self.sim.ball_in_plate()
            on = (np.abs(bp[:2]) < 0.125).all() and bp[2] > 0
            xy = bp[:2] + self.rng.normal(0, self.noise, 2) if on and self.rng.random() > 0.005 else None
        self.buf.append(None if xy is None else np.array(xy))
        return self.buf[0]

    def hold(self, seconds):
        for _ in range(int(round(seconds / CTRL_DT))):
            self.tick()

    def pause(self):  pass                        # sim time stands still during updates
    def resume(self): pass

    def place_ball(self):
        xy = self.rng.uniform(-0.04, 0.04, 2)
        q = self.sim.data.qpos; v = self.sim.data.qvel
        site = self.sim.data.site("plate_center"); R = site.xmat.reshape(3, 3)
        q[self.sim.bq:self.sim.bq + 3] = site.xpos + R @ np.array([xy[0], xy[1], self.sim.phys["ball_r"] + 1e-4])
        q[self.sim.bq + 3:self.sim.bq + 7] = [1, 0, 0, 0]
        v[self.sim.bv:self.sim.bv + 6] = 0
        self.mujoco.mj_forward(self.sim.model, self.sim.data)
        self.buf.clear()
        self.hold(0.3)

    def truth(self):
        return self.sim.ball_in_plate()[:2]

    def close(self):
        pass
