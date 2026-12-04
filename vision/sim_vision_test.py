"""
Validate the vision pipeline on MuJoCo-rendered overhead frames (true ball position known).
1) orientation calibration from 4 tilted frames
2) open-loop accuracy: PPO drives the plate (true-state obs), vision measures every frame
3) closed loop: PPO driven ONLY by vision (camera -> tracker -> observer -> policy)
"""
import os, sys, time, json
os.environ.setdefault("MUJOCO_GL", "egl")
for _p in ("../sim/Mujoco sim", "../patrick_sim"):
    if os.path.isdir(_p): sys.path.insert(0, _p)
import numpy as np, cv2, mujoco, imageio
from stable_baselines3 import PPO
from pass_env import PatrickPassEnv
from tracker import VisionConfig, PlateBallTracker, calibrate_orientation
from observer import Observer

W, H = 768, 432
rng = np.random.default_rng(0)
model = PPO.load(next(p for p in ("../hardware/policy/model.zip", "../patrick_sim/runs/ppo_pass/model.zip")
                      if os.path.exists(p)), device="cpu")


class Cam:
    def __init__(self, env):
        self.env = env
        self.r = mujoco.Renderer(env.sim.model, H, W)
    def frame(self):
        self.r.update_scene(self.env.sim.data, "overhead")
        rgb = self.r.render()
        bgr = cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR).astype(np.float32)
        bgr = cv2.GaussianBlur(bgr, (3, 3), 0.7) + rng.normal(0, 4.0, bgr.shape)   # sensor blur + noise
        return np.clip(bgr, 0, 255).astype(np.uint8)


def calibrate(env, cam, cfg):
    env.sim.reset(ball_xy=(5, 5))                          # ball out of the way
    trk = PlateBallTracker(cfg); out = []
    for tgt in ([30, 0], [-30, 0], [0, 30], [0, -30]):
        env.sim.step_servo(np.radians(tgt), 0.5)
        gray = cv2.cvtColor(cam.frame(), cv2.COLOR_BGR2GRAY)
        out.append(trk._find_plate_corners(gray))
    return calibrate_orientation(cfg, *out)


def run(ball="orange", closed_loop=False, seed=10_007, secs=12, video=None):
    env = PatrickPassEnv(randomize=True)
    if ball == "white":
        env.sim.model.geom_rgba[env.sim.ball_geom] = [0.96, 0.96, 0.94, 1]
    cam = Cam(env)
    cfg = VisionConfig(width=W, height=H, ball=ball)
    calibrate(env, cam, cfg)
    o, _ = env.reset(seed=seed)
    trk = PlateBallTracker(cfg)
    obsv = Observer(env.targets)
    errs, times, frames, info = [], [], [], {"passes": 0}
    for k in range(int(secs / 0.02)):
        f = cam.frame()
        t0 = time.perf_counter(); xy = trk.process(f, 0.02); times.append(time.perf_counter() - t0)
        truth = env.sim.ball_in_plate()[:2]
        if xy is not None:
            errs.append(np.linalg.norm(xy - truth))
        if closed_loop:
            ob = obsv.update(xy)
            ob[8:10] = env.targets[env.ti] / 0.125          # keep target bookkeeping in sync with env
            ob[10:12] = (env.targets[env.ti] - obsv.prev_meas) / 0.125 if obsv.prev_meas is not None else 0
            ob[12:14] = env.targets[1 - env.ti] / 0.125
            a = model.predict(ob, deterministic=True)[0]
            obsv.commit(a)
        else:
            a = model.predict(o, deterministic=True)[0]
        o, r, te, tr, info = env.step(a)
        if video is not None:
            frames.append(cv2.cvtColor(trk.draw(f), cv2.COLOR_BGR2RGB))
        if te or tr:
            break
    if video:
        imageio.mimsave(video, frames, fps=50, codec="libx264", quality=7)
    e = np.array(errs) * 1000
    return dict(ball=ball, closed_loop=closed_loop, frames=k + 1, detected=len(errs),
                err_mean_mm=round(float(e.mean()), 2), err_p95_mm=round(float(np.percentile(e, 95)), 2),
                err_max_mm=round(float(e.max()), 2), ms_per_frame=round(1000 * float(np.median(times)), 2),
                passes=info["passes"], fell=bool(te), tracker_stats=trk.stats)


if __name__ == "__main__":
    os.makedirs("out", exist_ok=True)
    res = [run("orange", False, video="out/vision_overlay_orange.mp4"),
           run("white", False),
           run("orange", True, video="out/vision_closed_loop_orange.mp4"),
           run("white", True)]
    for r in res: print(r)
    json.dump(res, open("out/vision_results.json", "w"), indent=1)
