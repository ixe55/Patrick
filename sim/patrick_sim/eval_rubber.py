import numpy as np
from stable_baselines3 import PPO
from pass_env import PatrickPassEnv, pd_policy, HALF
from patrick_mj import PHYS

class RubberEnv(PatrickPassEnv):
    """Solid rubber ball: 40 mm, ~1.2 g/cm3 -> ~40 g, solid-sphere inertia, more rolling resistance."""
    def __init__(self, roll=2e-4, mass=0.040, **kw):
        self.r_roll, self.r_mass = roll, mass; super().__init__(**kw)
    def _randomize_physics(self):
        super()._randomize_physics()
        m = self.sim.model; b = m.body("ball").id
        m.body_mass[b] = self.r_mass
        m.body_inertia[b] = 0.4 * self.r_mass * PHYS["ball_r"] ** 2     # solid sphere
        m.pair_friction[0, 3:5] = self.r_roll                           # rubber rolling resistance
        import mujoco; mujoco.mj_setConst(m, self.sim.data)              # refresh derived mass constants

model = PPO.load("runs/ppo_pass/model", device="cpu")
ppo = lambda o: model.predict(o, deterministic=True)[0]
pd = lambda o: pd_policy(o, kp=4.0, kd=1.4)

def ev(env_cls, pol, n=50, **kw):
    env = env_cls(randomize=True, **kw); P, F = [], 0
    for i in range(n):
        o, _ = env.reset(seed=10_000 + i); done = False
        while not done:
            o, r, te, tr, info = env.step(pol(o)); done = te or tr
        P.append(info["passes"]); F += te
    return round(np.mean(P), 1), F

for name, cls, kw in [("ping-pong (trained on)", PatrickPassEnv, {}),
                      ("solid rubber, low rolling resistance", RubberEnv, dict(roll=2e-5)),
                      ("solid rubber, realistic rolling resistance", RubberEnv, dict(roll=2e-4)),
                      ("solid rubber, high rolling resistance", RubberEnv, dict(roll=6e-4))]:
    print(f"{name:45s} PPO passes,falls={ev(cls, ppo, **kw)}   PD={ev(cls, pd, **kw)}")
