"""
Camera + vision in a background thread: every frame -> tracker -> latest ball measurement.
The control loop just reads `latest()` at 50 Hz, so vision never blocks control.
"""
import threading, time
import numpy as np
import cv2
import paths  # noqa: F401
from tracker import PlateBallTracker


class VisionThread:
    def __init__(self, cfg, fps=100, exposure_us=4000):
        from picamera2 import Picamera2
        self.cfg = cfg
        self.cam = Picamera2()
        conf = self.cam.create_video_configuration(
            main={"size": (cfg.width, cfg.height), "format": "RGB888"},   # BGR byte order for OpenCV
            controls={"FrameRate": fps, "ExposureTime": exposure_us}, buffer_count=4)
        self.cam.configure(conf)
        self.cam.start(); time.sleep(0.5)
        self.trk = PlateBallTracker(cfg)
        self.lock = threading.Lock()
        self._latest = (None, 0.0, 0)        # (xy or None, capture time, frame #)
        self.frame = None
        self.fps = 0.0
        self.running = True
        self.th = threading.Thread(target=self._loop, daemon=True); self.th.start()

    def _loop(self):
        t_prev, n, t0 = None, 0, time.perf_counter()
        while self.running:
            req = self.cam.capture_request()
            frame = req.make_array("main")
            ts = req.get_metadata()["SensorTimestamp"] * 1e-9
            req.release()
            dt = 0.01 if t_prev is None else ts - t_prev
            t_prev = ts
            xy = self.trk.process(frame, dt)
            n += 1
            with self.lock:
                self._latest = (xy, time.perf_counter(), n)
                self.frame = frame
            if n % 200 == 0:
                self.fps = 200 / (time.perf_counter() - t0); t0 = time.perf_counter()

    def latest(self):
        with self.lock:
            return self._latest

    def overlay(self):
        with self.lock:
            f = None if self.frame is None else self.frame.copy()
        return None if f is None else self.trk.draw(f)

    def stop(self):
        self.running = False; self.th.join(timeout=1); self.cam.stop()
