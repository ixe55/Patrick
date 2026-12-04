import time, numpy as np
from pass_env import PatrickPassEnv, pd_policy
def run(policy, n=20, randomize=True, seed0=0, **kw):
    env = PatrickPassEnv(randomize=randomize)
    P, F, R = [], 0, []
    for i in range(n):
        o, _ = env.reset(seed=seed0 + i); done = False; tot = 0
        while not done:
            o, r, term, trunc, info = env.step(policy(o, **kw)); tot += r; done = term or trunc
        P.append(info["passes"]); F += term; R.append(tot)
    return np.mean(P), np.std(P), F, np.mean(R)
t = time.time()
env = PatrickPassEnv(); o, _ = env.reset(seed=0)
for _ in range(2000):
    o, r, te, tr, _ = env.step(env.action_space.sample())
    if te or tr: env.reset()
print(f"env speed: {2000 / (time.time() - t):.0f} steps/s")
for kp, kd in [(2.7, 1.1), (4, 1.4), (6, 1.8), (8, 2.2)]:
    print(f"PD kp={kp} kd={kd}: passes/12s mean {run(pd_policy, kp=kp, kd=kd)[0]:.1f}  (std, falls, return) = {run(pd_policy, kp=kp, kd=kd)[1:]}")
