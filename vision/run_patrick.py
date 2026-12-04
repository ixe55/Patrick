"""
Main loop on the Pi:  camera -> tracker -> observer -> ONNX policy (50 Hz) -> servos.
  python run_patrick.py --policy patrick_pass_policy.onnx [--pd] [--show]
Vision runs every camera frame (~100 fps); the policy steps every 20 ms on the latest measurement,
exactly the control rate it was trained at.
"""
import argparse, time
import numpy as np, cv2
from tracker import PlateBallTracker
from observer import Observer, CTRL_DT
from hw import Camera, ServoOut, load_cfg

ap = argparse.ArgumentParser()
ap.add_argument("--policy", default="patrick_pass_policy.onnx")
ap.add_argument("--pd", action="store_true", help="use the PD baseline instead of the RL policy")
ap.add_argument("--show", action="store_true", help="live overlay window (slower)")
ap.add_argument("--targets", default="0.06,0,-0.06,0", help="A_x,A_y,B_x,B_y in metres (plate frame)")
args = ap.parse_args()

cfg = load_cfg()
cam, servo = Camera(cfg.width, cfg.height), ServoOut()
trk = PlateBallTracker(cfg)
t = [float(v) for v in args.targets.split(",")]
obs = Observer([t[0:2], t[2:4]])

if args.pd:
    def act(o):
        e, v = o[10:12] * 0.125, o[2:4] * 0.5
        return np.clip(-(4.0 * e - 1.4 * v) / 0.295 / np.radians(50), -1, 1)
else:
    import onnxruntime as ort
    sess = ort.InferenceSession(args.policy, providers=["CPUExecutionProvider"])
    act = lambda o: sess.run(None, {"obs": o[None]})[0][0]

servo.write(np.zeros(2))
next_ctrl = time.perf_counter()
latest, n_frames, t0 = None, 0, time.perf_counter()
try:
    while True:
        frame, dt = cam.read()
        xy = trk.process(frame, dt)
        if xy is not None:
            latest = xy
        n_frames += 1
        now = time.perf_counter()
        if now >= next_ctrl:                                  # 50 Hz control step
            next_ctrl += CTRL_DT
            if now - next_ctrl > CTRL_DT: next_ctrl = now + CTRL_DT   # don't try to catch up
            o = obs.update(latest)
            a = act(o)
            servo.write(obs.commit(a))
            latest = None if trk.lost > 10 else latest           # ball gone -> stop trusting old value
        if args.show:
            cv2.imshow("patrick", trk.draw(frame))
            if cv2.waitKey(1) == 27: break
        if n_frames % 500 == 0:
            el = time.perf_counter() - t0
            print(f"{n_frames / el:5.1f} fps  passes={obs.passes}  ball={latest}  stats={trk.stats}")
except KeyboardInterrupt:
    pass
finally:
    servo.write(np.zeros(2))
