"""
PatrickPass-v0: roll the ball to target A, then to B, then back to A... as many passes as possible.

Realism (sim-to-real minded):
  * 50 Hz control (standard servo frame rate), servo slew + torque limits from Patrick.
  * Camera model: ball position in the plate frame, delayed 1-2 control steps, 1.5 mm noise.
    Velocity is estimated on-board by filtered finite differences (the policy never sees true velocity).
  * Domain randomization each episode: friction, servo speed, ball & plate mass, latency, servo trim.
"""
import numpy as np
import gymnasium as gym
from gymnasium import spaces
from collections import deque
from patrick_mj import Patrick, PHYS

HALF = 0.125           # plate half-size
CTRL_DT = 0.02         # 50 Hz
SIM_DT = 0.002


class PatrickPassEnv(gym.Env):
    metadata = {"render_modes": ["rgb_array"], "render_fps": 50}

    def __init__(self, randomize=True, episode_s=12.0, pass_radius=0.02, pass_speed=0.25,
                 render_mode=None, seed=None):
        super().__init__()
        self.randomize, self.T = randomize, int(episode_s / CTRL_DT)
        self.pass_radius, self.pass_speed = pass_radius, pass_speed
        self.render_mode = render_mode
        self.sim = Patrick(dt=SIM_DT, bouncy=False)
        self.action_space = spaces.Box(-1.0, 1.0, (2,), np.float32)
        # obs: ball_xy(2) vel_est(2) setpoint(2) prev_action(2) target(2) target-ball(2) other_target(2)
        self.observation_space = spaces.Box(-5.0, 5.0, (14,), np.float32)
        self._renderer = None
        self.np_random, _ = gym.utils.seeding.np_random(seed)

    # ---------------------------------------------------------------- helpers
    def _randomize_physics(self):
        r = self.np_random
        m = self.sim.model
        if self.randomize:
            mu = r.uniform(0.4, 0.8)
            self.sim.phys["servo_speed"] = PHYS["servo_speed"] * r.uniform(0.8, 1.2)
            self.latency = int(r.integers(1, 3))
            self.trim = r.normal(0, np.radians(1.0), 2)
            ball_m = PHYS["ball_m"] * r.uniform(0.9, 1.1)
            plate_scale = r.uniform(0.8, 1.2)
        else:
            mu, self.latency, self.trim, ball_m, plate_scale = 0.6, 1, np.zeros(2), PHYS["ball_m"], 1.0
            self.sim.phys["servo_speed"] = PHYS["servo_speed"]
        m.pair_friction[0, :2] = mu
        b = m.body("ball").id
        m.body_mass[b] = ball_m
        m.body_inertia[b] = 2 / 3 * ball_m * PHYS["ball_r"] ** 2
        p = m.body("plate").id
        if not hasattr(self, "_plate_m0"):
            self._plate_m0, self._plate_I0 = m.body_mass[p].copy(), m.body_inertia[p].copy()
        m.body_mass[p] = self._plate_m0 * plate_scale
        m.body_inertia[p] = self._plate_I0 * plate_scale

    def _new_targets(self):
        r = self.np_random
        ang = r.uniform(0, np.pi)
        d = r.uniform(0.08, 0.16)
        c = r.uniform(-0.015, 0.015, 2)
        u = np.array([np.cos(ang), np.sin(ang)])
        self.targets = [c + u * d / 2, c - u * d / 2]
        self.ti = 0

    def _measure(self):
        """Camera: true ball xy in plate frame + noise, pushed into a latency buffer."""
        true = self.sim.ball_in_plate()[:2]
        noise = self.np_random.normal(0, 0.0015, 2) if self.randomize else np.zeros(2)
        self.buf.append(true + noise)
        meas = self.buf[0] if len(self.buf) > self.latency else self.buf[-1]
        v_raw = (meas - self.prev_meas) / CTRL_DT
        self.vel_est = 0.5 * self.vel_est + 0.5 * v_raw
        self.prev_meas = meas
        return meas

    def _obs(self, meas):
        tgt, oth = self.targets[self.ti], self.targets[1 - self.ti]
        return np.concatenate([meas / HALF, self.vel_est / 0.5,
                               self.sim.setpoint / PHYS["servo_range"], self.prev_action,
                               tgt / HALF, (tgt - meas) / HALF, oth / HALF]).astype(np.float32)

    # ---------------------------------------------------------------- gym API
    def reset(self, seed=None, options=None):
        if seed is not None:
            self.np_random, _ = gym.utils.seeding.np_random(seed)
        self._randomize_physics()
        xy = self.np_random.uniform(-0.04, 0.04, 2)
        self.sim.reset(ball_xy=xy)
        self._new_targets()
        self.t, self.passes = 0, 0
        self.prev_action = np.zeros(2)
        self.buf = deque(maxlen=self.latency + 1)
        self.prev_meas, self.vel_est = xy.copy(), np.zeros(2)
        meas = self._measure()
        self.prev_dist = np.linalg.norm(self.targets[self.ti] - self.sim.ball_in_plate()[:2])
        return self._obs(meas), {}

    def step(self, action):
        a = np.clip(np.asarray(action, dtype=np.float64), -1, 1)
        self.sim.step_servo(a * PHYS["servo_range"] + self.trim, CTRL_DT)
        self.t += 1
        bp = self.sim.ball_in_plate()
        xy_true = bp[:2]
        meas = self._measure()

        # reward: progress toward current target (true state; reward is only used in sim)
        dist = np.linalg.norm(self.targets[self.ti] - xy_true)
        reward = 50.0 * (self.prev_dist - dist)
        reward -= 0.02 * np.sum((a - self.prev_action) ** 2)
        speed = np.linalg.norm(self.sim.ball_vel()[:2])
        if dist < self.pass_radius and speed < self.pass_speed:
            reward += 5.0
            self.passes += 1
            self.ti = 1 - self.ti
            dist = np.linalg.norm(self.targets[self.ti] - xy_true)
        self.prev_dist = dist
        self.prev_action = a

        off = (np.abs(xy_true) > HALF - 0.005).any() or bp[2] < 0.0
        terminated = bool(off)
        if off:
            reward -= 10.0
        truncated = self.t >= self.T
        return self._obs(meas), float(reward), terminated, truncated, {"passes": self.passes}

    # ---------------------------------------------------------------- render
    def render(self, width=640, height=480):
        import mujoco
        if self._renderer is None:
            self._renderer = mujoco.Renderer(self.sim.model, height, width)
            self._cam = mujoco.MjvCamera()
            self._cam.lookat[:] = [0, 0, 0.12]; self._cam.distance = 0.55
            self._cam.elevation = -30; self._cam.azimuth = 120
        self._renderer.update_scene(self.sim.data, self._cam)
        # draw targets as markers on the plate
        scn = self._renderer.scene
        site = self.sim.data.site("plate_center")
        R = site.xmat.reshape(3, 3)
        for i, tg in enumerate(self.targets):
            if scn.ngeom >= scn.maxgeom: break
            p = site.xpos + R @ np.array([tg[0], tg[1], 0.0006])
            rgba = [0.1, 0.8, 0.2, 0.9] if i == self.ti else [0.3, 0.3, 0.9, 0.6]
            mujoco.mjv_initGeom(scn.geoms[scn.ngeom], mujoco.mjtGeom.mjGEOM_CYLINDER,
                                [self.pass_radius, 0.0004, 0.0004], p, R.flatten(), rgba)
            scn.ngeom += 1
        return self._renderer.render()


def pd_policy(obs, kp=2.7, kd=1.1):
    """Classical baseline: PD on (target - ball) with estimated velocity -> plate tilt -> servo angle.
    Ball accel = 0.6 g sin(theta) for a hollow sphere; servo->plate gain ~0.295 rad/rad."""
    e = obs[10:12] * HALF
    v = obs[2:4] * 0.5
    tilt = kp * e - kd * v                       # desired 'downhill' tilt toward target (rad)
    servo = -tilt / 0.295                        # servo X up raises +x edge -> pushes ball to -x
    return np.clip(servo / PHYS["servo_range"], -1, 1)


gym.register("PatrickPass-v0", entry_point=PatrickPassEnv)
