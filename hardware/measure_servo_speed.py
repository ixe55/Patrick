"""
Measure the real servo speed with the camera (ball removed, orientation calibrated).
  python measure_servo_speed.py
Steps servo X from -40 to +40 deg, tracks the plate tilt at camera rate, saves servo_speed to config.json.
If it's far from 0.11 s/60deg (what the sim assumed), retrain in sim with the measured value
(sim/patrick_sim/patrick_mj.py PHYS["servo_speed"]) before fine-tuning on the robot.
"""
import time
import numpy as np, cv2
import paths  # noqa: F401
import config
from pwm_servo import Servos
from tracker import PlateBallTracker

GAIN = 0.295
conf = config.load(); servos = Servos(**conf["servos"])
from picamera2 import Picamera2
v = conf["vision"]; cam = Picamera2()
cam.configure(cam.create_video_configuration(main={"size": (v["width"], v["height"]), "format": "RGB888"},
                                             controls={"FrameRate": 120, "ExposureTime": 3000}))
cam.start(); time.sleep(0.5)
trk = PlateBallTracker(config.vision_cfg(conf))
speeds = []
for trial in range(3):
    servos.write(np.radians([-40, 0])); time.sleep(1.0)
    for _ in range(10): trk._update_pose(cv2.cvtColor(cam.capture_array("main"), cv2.COLOR_BGR2GRAY))
    ts, tilt = [], []
    servos.write(np.radians([40, 0])); t0 = time.perf_counter()
    while time.perf_counter() - t0 < 0.7:
        req = cam.capture_request(); f = req.make_array("main")
        t = req.get_metadata()["SensorTimestamp"] * 1e-9; req.release()
        trk._update_pose(cv2.cvtColor(f, cv2.COLOR_BGR2GRAY)); ts.append(t); tilt.append(trk.plate_tilt())
    tilt = np.array(tilt); ax = int(np.argmax(np.ptp(tilt, axis=0)))
    th = tilt[:, ax]; ts = np.array(ts) - ts[0]
    rate = np.abs(np.gradient(th, ts))
    speeds.append(np.percentile(rate, 90) / GAIN)
    print(f"trial {trial}: plate swing {np.degrees(np.ptp(th)):.1f} deg, servo ~{np.degrees(speeds[-1]):.0f} deg/s")
servos.level()
sp = float(np.median(speeds)); s60 = np.radians(60) / sp
conf["servo_speed_s_per_60deg"] = round(s60, 4); config.save(conf)
print(f"=> {s60:.3f} s/60deg saved to config.json (sim assumed 0.110)")
if abs(s60 - 0.11) / 0.11 > 0.25:
    print("   >25% off: retrain the sim policy with this servo speed before on-robot fine-tuning.")
