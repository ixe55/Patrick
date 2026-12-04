"""
On the Pi, once (and whenever the camera moves). Remove the ball first.
  python calibrate.py [orange|white]
Tilts each axis +/-30 deg, finds which image corner is which plate corner, saves vision_cfg.json.
Then checks the result: prints the plate tilt measured by vision for each servo command.
"""
import sys, time
import numpy as np, cv2
from tracker import VisionConfig, PlateBallTracker, calibrate_orientation
from hw import Camera, ServoOut, save_cfg

ball = sys.argv[1] if len(sys.argv) > 1 else "orange"
cam, servo = Camera(), ServoOut()
cfg = VisionConfig(ball=ball)
trk = PlateBallTracker(cfg)


def corners_at(cmd_deg):
    servo.write(np.radians(cmd_deg)); time.sleep(0.6)
    for _ in range(5): frame, _ = cam.read()          # flush stale frames
    pts = trk._find_plate_corners(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    if pts is None:
        cv2.imwrite("calib_fail.png", frame)
        raise SystemExit(f"plate not found at {cmd_deg}; see calib_fail.png (border visible? lighting?)")
    return pts


shots = [corners_at(c) for c in ([30, 0], [-30, 0], [0, 30], [0, -30])]
calibrate_orientation(cfg, *shots)
servo.write(np.zeros(2)); time.sleep(0.5)
save_cfg(cfg)
print("saved vision_cfg.json, ref corners (+a+a, +a-a, -a-a, -a+a):\n", np.round(cfg.ref_corners, 1))

# sanity check: vision-measured tilt vs command (expect ~0.295 rad plate per rad servo)
trk = PlateBallTracker(cfg)
for cmd in ([0, 0], [30, 0], [0, 30]):
    servo.write(np.radians(cmd)); time.sleep(0.6)
    for _ in range(5): frame, dt = cam.read(); trk._update_pose(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    print(f"servo {cmd} deg -> plate tilt (vision) {np.round(np.degrees(trk.plate_tilt()), 1)} deg")
servo.write(np.zeros(2))
cv2.imwrite("calib_overlay.png", trk.draw(frame))
print("check calib_overlay.png: red arrow = plate +x (toward X servo), blue = +y")
