"""
Run a policy on the robot (no learning): self-passes forever, with auto-reset and stats.
  python run_policy.py                          # newest fine-tuned policy if any, else the sim policy
  python run_policy.py --policy path/to/patrick_policy.onnx
  python run_policy.py --pd                     # classical PD baseline
  python run_policy.py --show                   # live camera overlay (needs a display)
"""
import argparse, glob, os, time
import numpy as np
import paths
import config
from backends import HardwareBackend
from real_env import PatrickRealEnv, pd_action

HERE = os.path.dirname(os.path.abspath(__file__))
ap = argparse.ArgumentParser()
ap.add_argument("--policy", default=None)
ap.add_argument("--pd", action="store_true")
ap.add_argument("--show", action="store_true")
ap.add_argument("--episodes", type=int, default=0, help="0 = run until Ctrl-C")
args = ap.parse_args()

conf = config.load()
backend = HardwareBackend(conf)
env = PatrickRealEnv(backend, servo_speed=config.servo_speed(conf), log=False)

if args.pd:
    act, name = pd_action, "PD baseline"
else:
    import onnxruntime as ort
    path = args.policy
    if path is None:
        tuned = sorted(glob.glob(os.path.join(HERE, "runs_real", "*_hw", "patrick_policy.onnx")))
        path = tuned[-1] if tuned else os.path.join(HERE, "..", "vision", "patrick_pass_policy.onnx")
        if not os.path.exists(path):
            path = os.path.join(HERE, "..", "patrick_vision", "patrick_pass_policy.onnx")
    sess = ort.InferenceSession(path, providers=["CPUExecutionProvider"])
    act, name = (lambda o: sess.run(None, {"obs": o[None]})[0][0]), os.path.relpath(path, HERE)
print("running", name)

P, F, ep = [], 0, 0
try:
    while args.episodes == 0 or ep < args.episodes:
        o, _ = env.reset(); done = False
        while not done:
            o, r, te, tr, info = env.step(act(o)); done = te or tr
            if args.show:
                import cv2
                img = backend.vision.overlay()
                if img is not None:
                    cv2.imshow("patrick", img); cv2.waitKey(1)
        ep += 1; P.append(info["passes"]); F += te
        print(f"episode {ep}: {info['passes']} passes{' (fell)' if te else ''}   "
              f"avg {np.mean(P):.1f}, falls {F}/{ep}, vision {backend.vision.fps:.0f} fps", flush=True)
except KeyboardInterrupt:
    pass
finally:
    backend.close()
