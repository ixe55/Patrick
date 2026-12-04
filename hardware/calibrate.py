"""
One-time calibration on the robot. Saves everything into hardware/config.json.
  python calibrate.py orientation     # ball OFF the plate: which image corner is which plate corner
  python calibrate.py trim            # ball ON the plate: servo offsets that make the plate truly level
  python calibrate.py check           # prints vision-measured tilt per command + saves calib_overlay.png

Trim matters: in the twin, a 3-4 deg servo offset cut the sim policy from 24 to ~12 passes.
"Level" must mean level to GRAVITY (the camera may not be square to it), so trim uses the ball:
a PD+integral controller holds the ball still at the centre; the average command it needs is the offset.
"""
import sys, time
import numpy as np, cv2
import paths  # noqa: F401
import config
from pwm_servo import Servos
from tracker import PlateBallTracker, calibrate_orientation

mode = sys.argv[1] if len(sys.argv) > 1 else "orientation"
conf = config.load()
servos = Servos(**conf["servos"])


def raw_camera():
    from picamera2 import Picamera2
    cam = Picamera2()
    v = conf["vision"]
    cam.configure(cam.create_video_configuration(main={"size": (v["width"], v["height"]), "format": "RGB888"},
                                                 controls={"ExposureTime": 4000}))
    cam.start(); time.sleep(0.5)
    return cam


if mode == "orientation":
    cam = raw_camera(); cfg = config.vision_cfg(conf); trk = PlateBallTracker(cfg)
    shots = []
    for cmd in ([30, 0], [-30, 0], [0, 30], [0, -30]):
        servos.write(np.radians(cmd)); time.sleep(0.7)
        for _ in range(5): frame = cam.capture_array("main")
        pts = trk._find_plate_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        if pts is None:
            cv2.imwrite("calib_fail.png", frame)
            sys.exit(f"plate not found at servo {cmd} deg; see calib_fail.png (dark border? lighting? framing?)")
        shots.append(pts)
    calibrate_orientation(cfg, *shots)
    servos.level()
    conf["vision"]["ref_corners"] = cfg.ref_corners.tolist(); config.save(conf)
    print("orientation saved. Now run:  python calibrate.py check")

elif mode == "check":
    cam = raw_camera(); cfg = config.vision_cfg(conf); trk = PlateBallTracker(cfg)
    for cmd in ([0, 0], [30, 0], [0, 30]):
        servos.write(np.radians(cmd)); time.sleep(0.7)
        for _ in range(5):
            frame = cam.capture_array("main"); trk._update_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
        print(f"servo {cmd} deg -> plate tilt seen by camera {np.round(np.degrees(trk.plate_tilt()), 1)} deg "
              f"(expect ~{0.295 * 30:.1f} deg on one axis for 30)")
    servos.level()
    cv2.imwrite("calib_overlay.png", trk.draw(frame))
    print("calib_overlay.png: RED arrow must point toward the X servo, BLUE toward the Y servo.\n"
          "If an axis is mirrored, flip that servo's 'sign' in config.json and redo orientation.")

elif mode == "trim":
    from camera import VisionThread
    vt = VisionThread(config.vision_cfg(conf))
    print("put the ball on the plate... holding it at the centre for 12 s")
    integ, v, prev, cmds = np.zeros(2), np.zeros(2), None, []
    t_end = time.perf_counter() + 14
    while time.perf_counter() < t_end:
        xy, tc, _ = vt.latest()
        if xy is not None and time.perf_counter() - tc < 0.06:
            if prev is not None:
                v = 0.5 * v + 0.5 * (xy - prev) / 0.02
            prev = xy
            integ += -xy * 0.02
            tilt = 3.0 * (-xy) - 1.2 * v + 1.5 * integ          # PD + integral on ball position
            u = np.clip(-tilt / 0.295, -np.radians(15), np.radians(15))
            servos.write(u)
            if time.perf_counter() > t_end - 10:                 # average over the last 10 s
                cmds.append(u)
        time.sleep(0.02)
    vt.stop(); servos.level()
    if len(cmds) < 200:
        sys.exit("ball wasn't tracked long enough; check lighting/vision and retry")
    off = np.mean(cmds, 0)
    s = conf["servos"]
    s["center_us"] = [float(c + sg * k * o) for c, sg, k, o in zip(s["center_us"], s["sign"], s["us_per_rad"], off)]
    config.save(conf)
    print(f"servo offsets {np.round(np.degrees(off), 2)} deg -> new center_us {np.round(s['center_us'], 1)} (saved)")
