"""Train PPO on PatrickPass-v0.  usage: python train.py [total_steps] [run_name]"""
import sys, os, json, time
import numpy as np
import torch
from stable_baselines3 import PPO
from stable_baselines3.common.vec_env import SubprocVecEnv, VecNormalize, VecMonitor
from stable_baselines3.common.callbacks import BaseCallback
from pass_env import PatrickPassEnv

TOTAL = int(float(sys.argv[1])) if len(sys.argv) > 1 else 3_000_000
RUN = sys.argv[2] if len(sys.argv) > 2 else "ppo_pass"
OUT = os.path.join("runs", RUN); os.makedirs(OUT, exist_ok=True)
torch.set_num_threads(1)


def make(i):
    def _f():
        return PatrickPassEnv(randomize=True, seed=1000 + i)
    return _f


class Log(BaseCallback):
    def __init__(self):
        super().__init__(); self.t0 = time.time(); self.hist = []; self.ep_passes = []
    def _on_step(self):
        for info in self.locals["infos"]:
            if "episode" in info:
                self.ep_passes.append(info.get("passes", 0))
        if self.n_calls % 2500 == 0 and self.ep_passes:
            rec = dict(steps=self.num_timesteps, passes=float(np.mean(self.ep_passes[-50:])),
                       minutes=round((time.time() - self.t0) / 60, 1))
            self.hist.append(rec); print(rec, flush=True)
            json.dump(self.hist, open(os.path.join(OUT, "train_log.json"), "w"))
        if self.n_calls % 50000 == 0:
            self.model.save(os.path.join(OUT, "model"))
            self.training_env.save(os.path.join(OUT, "vecnorm.pkl"))
        return True


if __name__ == "__main__":
    venv = VecMonitor(SubprocVecEnv([make(i) for i in range(2)]), info_keywords=("passes",))
    venv = VecNormalize(venv, norm_obs=False, norm_reward=True, gamma=0.99)
    model = PPO("MlpPolicy", venv, n_steps=2048, batch_size=512, n_epochs=10, learning_rate=3e-4,
                gamma=0.99, gae_lambda=0.95, clip_range=0.2, ent_coef=0.0, verbose=0,
                policy_kwargs=dict(net_arch=dict(pi=[128, 128], vf=[128, 128]), log_std_init=-0.5),
                seed=0, device="cpu")
    model.learn(TOTAL, callback=Log())
    model.save(os.path.join(OUT, "model")); venv.save(os.path.join(OUT, "vecnorm.pkl"))
    print("done", flush=True)
