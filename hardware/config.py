"""hardware/config.json: vision calibration + servo calibration + measured servo speed, in one place."""
import json, os
import numpy as np
import paths  # noqa: F401
from tracker import VisionConfig

PATH = os.path.join(os.path.dirname(os.path.abspath(__file__)), "config.json")
DEFAULT = dict(
    vision=dict(width=768, height=432, fovy_deg=67.0, K=None, dist=None, border=0.004, ball="orange",
                ref_corners=None),
    servos=dict(backend="sysfs", pins=[12, 13], channels=[0, 1], sign=[1, 1], center_us=[1500, 1500],
                us_per_rad=[636.62, 636.62], freq=50),
    servo_speed_s_per_60deg=0.11,
)


def load(path=PATH):
    d = json.load(open(path)) if os.path.exists(path) else {}
    out = json.loads(json.dumps(DEFAULT))
    for k, v in d.items():
        if isinstance(v, dict): out[k].update(v)
        else: out[k] = v
    return out


def save(d, path=PATH):
    json.dump(d, open(path, "w"), indent=1)


def vision_cfg(d):
    v = d["vision"]
    cfg = VisionConfig(width=v["width"], height=v["height"], fovy_deg=v["fovy_deg"], border=v["border"],
                       ball=v["ball"], K=None if v["K"] is None else np.array(v["K"]),
                       dist=None if v["dist"] is None else np.array(v["dist"]))
    cfg.ref_corners = None if v["ref_corners"] is None else np.array(v["ref_corners"])
    return cfg


def servo_speed(d):
    return np.radians(60) / d["servo_speed_s_per_60deg"]
