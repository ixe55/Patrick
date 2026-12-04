"""
Fine-tune the sim policy on the robot until it's good enough.

  python train_real.py                      # real robot (hardware backend)
  python train_real.py --backend twin       # off-robot test on the mismatched MuJoCo twin

1. Baseline: run the sim policy as-is (deterministic) for --eval-episodes, record passes / falls.
2. Fine-tune: PPO continues from the sim weights with small, conservative updates
   (low LR, clip 0.1, target_kl). During every PPO update the plate is held safe by a PD keeper.
3. Stop when the last --window training episodes average >= --target-passes with fall rate
   <= --max-fall-rate (then confirm with a deterministic eval), or when --minutes runs out.
Everything is checkpointed every rollout; Ctrl-C is safe (saves, levels the plate).
Outputs in runs_real/<timestamp>/: model.zip, vecnorm.pkl, best_model.zip, patrick_policy.onnx,
progress.json, data_*.npz (all measured states/actions, for system ID later).
"""
import argparse, json, os, time
import numpy as np
import paths
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import DummyVecEnv, VecMonitor, VecNormalize
from stable_baselines3.common.callbacks import BaseCallback
import config
from real_env import PatrickRealEnv

ap = argparse.ArgumentParser()
ap.add_argument("--backend", default="hw", choices=["hw", "twin"])
ap.add_argument("--init", default=None, help="model.zip to start from (default: sim policy)")
ap.add_argument("--minutes", type=float, default=45)
ap.add_argument("--target-passes", type=float, default=20)
ap.add_argument("--max-fall-rate", type=float, default=0.10)
ap.add_argument("--window", type=int, default=20)
ap.add_argument("--eval-episodes", type=int, default=10)
ap.add_argument("--n-steps", type=int, default=1024)
ap.add_argument("--lr", type=float, default=5e-5)
ap.add_argument("--log-std", type=float, default=-1.2, help="exploration noise on the robot (sim ended ~-0.9)")
ap.add_argument("--twin-sim-speed", action="store_true", help="twin: count minutes in simulated time")
ap.add_argument("--twin-render", action="store_true", help="twin: render + real tracker (slow); default = vision error model")
args = ap.parse_args()

out = os.path.join(os.path.dirname(os.path.abspath(__file__)), "runs_real", time.strftime("%Y%m%d_%H%M%S") + f"_{args.backend}")
os.makedirs(out, exist_ok=True)
conf = config.load()

if args.backend == "hw":
    from backends import HardwareBackend
    backend = HardwareBackend(conf)
else:
    from backends import TwinBackend
    # deliberately different from the training sim (see README: sensitivity table)
    backend = TwinBackend(mismatch=dict(extra_latency=3, servo_s_per_60=0.18, horn_mm=12.5,
                                        trim_deg=(3, -2.5), friction=0.3), render=args.twin_render)

env = PatrickRealEnv(backend, servo_speed=config.servo_speed(conf))
sim = paths.sim_dir()
HERE = os.path.dirname(os.path.abspath(__file__))
init = args.init or next(p for p in (os.path.join(HERE, "policy", "model.zip"),
                                     os.path.join(sim, "runs", "ppo_pass", "model.zip")) if os.path.exists(p))
venv = VecMonitor(DummyVecEnv([lambda: env]), info_keywords=("passes", "fell"))
vn_path = os.path.join(os.path.dirname(init), "vecnorm.pkl")
venv = VecNormalize.load(vn_path, venv) if os.path.exists(vn_path) else VecNormalize(venv, norm_obs=False)
venv.training, venv.norm_obs, venv.norm_reward = True, False, True
model = PPO.load(init, env=venv, device="cpu", custom_objects=dict(
    learning_rate=args.lr, n_steps=args.n_steps, batch_size=256, n_epochs=5,
    clip_range=0.1, target_kl=0.015, ent_coef=0.0))
model.policy.log_std.data[:] = args.log_std


def evaluate(n, label):
    """Deterministic episodes, straight on the env (no learning)."""
    P, F = [], 0
    for _ in range(n):
        o, _ = env.reset(); done = False
        while not done:
            o, r, te, tr, info = env.step(model.predict(o, deterministic=True)[0]); done = te or tr
        P.append(info["passes"]); F += te
    res = dict(label=label, passes=float(np.mean(P)), passes_std=float(np.std(P)), falls=int(F), episodes=n)
    print(res, flush=True)
    return res


class Fine(BaseCallback):
    def __init__(self):
        super().__init__()
        self.t0 = time.time(); self.eps = []; self.hist = []; self.best = -1; self.rollout = 0
        self.sim_seconds = 0.0

    def _on_training_start(self):
        self.step0 = self.num_timesteps                    # sim policy's counter continues; count from here

    def _on_rollout_start(self):
        env.resume()

    def _on_rollout_end(self):
        env.pause()                                        # PD keeper holds the ball during the update
        self.rollout += 1
        np.savez_compressed(os.path.join(out, f"data_{self.rollout:04d}.npz"), steps=env.pop_log())
        w = self.eps[-args.window:]
        rec = dict(rollout=self.rollout, steps=self.num_timesteps - self.step0, minutes=self.minutes(),
                   episodes=len(self.eps),
                   passes=float(np.mean([e[0] for e in w])) if w else None,
                   fall_rate=float(np.mean([e[1] for e in w])) if w else None)
        self.hist.append(rec); print(rec, flush=True)
        json.dump(dict(baseline=baseline, history=self.hist), open(os.path.join(out, "progress.json"), "w"), indent=1)
        model.save(os.path.join(out, "model")); venv.save(os.path.join(out, "vecnorm.pkl"))
        if w and len(w) >= min(args.window, 5):
            score = rec["passes"] * (1 - rec["fall_rate"])
            if score > self.best:
                self.best = score; model.save(os.path.join(out, "best_model"))

    def minutes(self):
        if args.backend == "twin" and args.twin_sim_speed:
            return round((self.num_timesteps - self.step0) * 0.02 / 60, 2)
        return round((time.time() - self.t0) / 60, 2)

    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.eps.append((info["passes"], float(info["fell"])))
        w = self.eps[-args.window:]
        if len(w) >= args.window and np.mean([e[0] for e in w]) >= args.target_passes \
                and np.mean([e[1] for e in w]) <= args.max_fall_rate:
            print(">>> target reached on training episodes", flush=True); return False
        return self.minutes() < args.minutes


def export_onnx(m, path):
    import torch
    class Actor(torch.nn.Module):
        def __init__(self, p):
            super().__init__(); self.f = p.mlp_extractor.policy_net; self.a = p.action_net
        def forward(self, x): return torch.clamp(self.a(self.f(x)), -1, 1)
    torch.onnx.export(Actor(m.policy).eval(), torch.zeros(1, 14), path, input_names=["obs"],
                      output_names=["servo_cmd"], opset_version=17, dynamo=False)  # legacy exporter: single self-contained file


try:
    baseline = evaluate(args.eval_episodes, "sim policy (before fine-tuning)")
    model.learn(total_timesteps=10_000_000, callback=Fine(), reset_num_timesteps=False)
finally:
    env.resume()
    model.save(os.path.join(out, "model")); venv.save(os.path.join(out, "vecnorm.pkl"))

final = evaluate(args.eval_episodes, "fine-tuned (final)")
if os.path.exists(os.path.join(out, "best_model.zip")):
    best_m = PPO.load(os.path.join(out, "best_model"), device="cpu")
    keep, model = model, best_m
    best = evaluate(args.eval_episodes, "fine-tuned (best checkpoint)")
    if best["passes"] * (1 - best["falls"] / best["episodes"]) < final["passes"] * (1 - final["falls"] / final["episodes"]):
        model, best = keep, final
else:
    best = final
export_onnx(model, os.path.join(out, "patrick_policy.onnx"))
json.dump(dict(baseline=baseline, final=final, chosen=best), open(os.path.join(out, "summary.json"), "w"), indent=1)
backend.close()
print(f"\nbaseline {baseline['passes']:.1f} passes, {baseline['falls']} falls  ->  "
      f"fine-tuned {best['passes']:.1f} passes, {best['falls']} falls   (saved in {out})")
