"""Evaluate PPO vs PD on identical seeds, render videos, plot curves, export policy for the Pi."""
import os, sys, json
os.environ.setdefault("MUJOCO_GL", "egl")
import numpy as np, imageio
import matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
import torch
from stable_baselines3 import PPO
from pass_env import PatrickPassEnv, pd_policy

RUN = sys.argv[1] if len(sys.argv) > 1 else "runs/ppo_pass"
model = PPO.load(os.path.join(RUN, "model"), device="cpu")
ppo = lambda o: model.predict(o, deterministic=True)[0]
pd = lambda o: pd_policy(o, kp=4.0, kd=1.4)


def evaluate(policy, n=50, randomize=True, seed0=10_000):
    env = PatrickPassEnv(randomize=randomize)
    passes, falls, gaps = [], 0, []
    for i in range(n):
        o, _ = env.reset(seed=seed0 + i); done = False; last = 0; t = 0
        while not done:
            o, r, te, tr, info = env.step(policy(o)); done = te or tr; t += 1
            if info["passes"] > last:
                gaps.append(t * 0.02); t = 0; last = info["passes"]
        passes.append(info["passes"]); falls += te
    return dict(passes_mean=float(np.mean(passes)), passes_std=float(np.std(passes)),
                falls=int(falls), episodes=n,
                sec_per_pass=float(np.median(gaps)) if gaps else None)


res = {}
for name, pol in [("PPO", ppo), ("PD", pd)]:
    for rnd in (True, False):
        key = f"{name}_{'randomized' if rnd else 'nominal'}"
        res[key] = evaluate(pol, randomize=rnd); print(key, res[key])
json.dump(res, open(os.path.join(RUN, "eval.json"), "w"), indent=1)


def video(policy, fname, seed=10_007, secs=12):
    env = PatrickPassEnv(randomize=True); o, _ = env.reset(seed=seed)
    frames, trace = [], []
    for _ in range(int(secs / 0.02)):
        o, r, te, tr, info = env.step(policy(o))
        frames.append(env.render(640, 480)); trace.append(env.sim.ball_in_plate()[:2].copy())
        if te or tr: break
    imageio.mimsave(fname, frames, fps=50, codec="libx264", quality=7)
    return np.array(trace), env.targets, info["passes"]


tr_ppo, tg, n_ppo = video(ppo, os.path.join(RUN, "ppo_passes.mp4"))
tr_pd, _, n_pd = video(pd, os.path.join(RUN, "pd_passes.mp4"))

# plots
fig, ax = plt.subplots(1, 2, figsize=(12, 5))
log = json.load(open(os.path.join(RUN, "train_log.json")))
ax[0].plot([l["steps"] / 1e6 for l in log], [l["passes"] for l in log], label="PPO (training, randomized)")
ax[0].axhline(res["PD_randomized"]["passes_mean"], ls="--", c="gray", label="PD baseline (eval)")
ax[0].set_xlabel("env steps (M)"); ax[0].set_ylabel("passes per 12 s episode"); ax[0].legend(); ax[0].grid(alpha=.3)
ax[0].set_title("Learning curve")
for tr, lab in [(tr_ppo, f"PPO ({n_ppo} passes)"), (tr_pd, f"PD ({n_pd} passes)")]:
    ax[1].plot(tr[:, 0] * 1000, tr[:, 1] * 1000, lw=1, label=lab)
for t in tg:
    ax[1].add_patch(plt.Circle(t * 1000, 20, color="g", alpha=.25))
ax[1].add_patch(plt.Rectangle((-125, -125), 250, 250, fill=False))
ax[1].set_aspect("equal"); ax[1].set_xlim(-130, 130); ax[1].set_ylim(-130, 130)
ax[1].set_title("Ball path on the plate, same 12 s episode (mm)"); ax[1].legend(); ax[1].grid(alpha=.3)
plt.tight_layout(); plt.savefig(os.path.join(RUN, "results.png"), dpi=110)

# export policy (deterministic actor) for the Pi: ONNX, input = 14-dim obs, output = 2 servo commands in [-1,1]
class Actor(torch.nn.Module):
    def __init__(self, p):
        super().__init__(); self.f = p.mlp_extractor.policy_net; self.a = p.action_net
    def forward(self, x): return torch.clamp(self.a(self.f(x)), -1, 1)
actor = Actor(model.policy).eval()
torch.onnx.export(actor, torch.zeros(1, 14), os.path.join(RUN, "patrick_pass_policy.onnx"),
                  input_names=["obs"], output_names=["servo_cmd"], opset_version=17)
print("done")
