"""
Measure the real servo speed with the camera (the sim's most important unknown).
  python measure_servo_speed.py        (ball removed, vision_cfg.json present)
Steps servo X from -40 to +40 deg and records the vision-measured plate tilt at camera rate.
Prints the peak plate rate and the implied servo speed in s/60deg -> put it in
patrick_sim/patrick_mj.py PHYS["servo_speed"] and vision/observer.py SERVO_SPEED, then retrain.
"""
import time
import numpy as np, cv2
from tracker import PlateBallTracker
from hw import Camera, ServoOut, load_cfg

GAIN = 0.295                       # plate rad per servo rad (CAD kinematics, small-angle)
cfg = load_cfg(); cam, servo = Camera(cfg.width, cfg.height, fps=120), ServoOut()
trk = PlateBallTracker(cfg)
servo.write(np.radians([-40, 0])); time.sleep(1.0)
for _ in range(10): f, _ = cam.read(); trk._update_pose(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
ts, tilt = [], []
servo.write(np.radians([40, 0])); t0 = time.perf_counter()
while time.perf_counter() - t0 < 0.6:
    f, dt = cam.read(); trk._update_pose(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY))
    ts.append(time.perf_counter() - t0); tilt.append(trk.plate_tilt())
servo.write(np.zeros(2))
tilt = np.array(tilt); ax = int(np.argmax(np.ptp(tilt, axis=0)))
th = np.unwrap(tilt[:, ax]); ts = np.array(ts)
rate = np.abs(np.gradient(th, ts))
peak = np.percentile(rate, 95)
servo_speed = peak / GAIN
print(f"plate swing {np.degrees(np.ptp(th)):.1f} deg, peak plate rate {np.degrees(peak):.0f} deg/s")
print(f"=> servo speed ~ {np.degrees(servo_speed):.0f} deg/s = {60 / np.degrees(servo_speed):.3f} s/60deg "
      f"(sim assumed 0.110 s/60deg)")
