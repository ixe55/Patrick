"""
Hardware layer for the Pi 5 (UNTESTED on hardware: written against the picamera2 and
adafruit-circuitpython-servokit APIs; check pins/channels/pulse widths on your build).

Camera: picamera2, 768x432 BGR at up to ~100+ fps (scaled by the ISP, free on the CPU).
Servos: PCA9685 board over I2C (adafruit ServoKit). Hardware PWM on the Pi works too: swap ServoOut.
"""
import json, time
import numpy as np

SERVO_RANGE = np.radians(50)


class Camera:
    def __init__(self, width=768, height=432, fps=100):
        from picamera2 import Picamera2
        self.cam = Picamera2()
        cfg = self.cam.create_video_configuration(
            main={"size": (width, height), "format": "RGB888"},      # RGB888 = BGR byte order (OpenCV)
            controls={"FrameRate": fps, "ExposureTime": 4000})        # short exposure: less motion blur
        self.cam.configure(cfg)
        self.cam.start()
        time.sleep(0.5)
        self.t_prev = None

    def read(self):
        """Returns (bgr_frame, dt_seconds) using the sensor timestamp."""
        req = self.cam.capture_request()
        frame = req.make_array("main")
        ts = req.get_metadata()["SensorTimestamp"] * 1e-9
        req.release()
        dt = 0.01 if self.t_prev is None else ts - self.t_prev
        self.t_prev = ts
        return frame, dt


class ServoOut:
    """servo angle (rad, + raises the +x / +y plate edge) -> PCA9685 pulse."""

    def __init__(self, channels=(0, 1), sign=(1, 1), center_us=(1500, 1500), us_per_rad=None,
                 pulse_range=(500, 2500)):
        from adafruit_servokit import ServoKit
        self.kit = ServoKit(channels=16)
        self.ch, self.sign, self.center = channels, np.array(sign), np.array(center_us, float)
        # typical: 2000 us span over 180 deg -> 636.6 us/rad (verify with your servo)
        self.k = us_per_rad or 2000.0 / np.pi
        for c in channels:
            self.kit.servo[c].set_pulse_width_range(*pulse_range)
            self.kit.servo[c].actuation_range = 180
        self.lo, self.hi = pulse_range

    def write(self, angles_rad):
        a = np.clip(angles_rad, -SERVO_RANGE, SERVO_RANGE)
        us = np.clip(self.center + self.sign * a * self.k, self.lo, self.hi)
        for c, u in zip(self.ch, us):
            # ServoKit takes degrees over actuation_range; convert pulse -> degrees
            self.kit.servo[c].angle = (u - self.lo) / (self.hi - self.lo) * 180.0


def save_cfg(cfg, path="vision_cfg.json"):
    json.dump(dict(width=cfg.width, height=cfg.height, K=cfg.K.tolist(), dist=np.ravel(cfg.dist).tolist(),
                   ref_corners=None if cfg.ref_corners is None else cfg.ref_corners.tolist(),
                   border=cfg.border, ball=cfg.ball), open(path, "w"), indent=1)


def load_cfg(path="vision_cfg.json"):
    from tracker import VisionConfig
    d = json.load(open(path))
    cfg = VisionConfig(width=d["width"], height=d["height"], K=np.array(d["K"]), dist=np.array(d["dist"]),
                       border=d["border"], ball=d["ball"])
    cfg.ref_corners = None if d["ref_corners"] is None else np.array(d["ref_corners"])
    return cfg
