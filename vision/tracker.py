"""
Patrick vision: ball position in the PLATE frame from one overhead camera.

Pipeline per frame (OpenCV, all cheap ops):
  1. Plate: 4x-downscaled grayscale -> threshold -> contours -> the bright quad enclosed by the
     dark border -> 4 corners -> cornerSubPix at full res -> solvePnP (IPPE, planar) = plate pose.
  2. Ball: colour mask in a small ROI around the predicted position (full-plate search if lost)
     -> connected components -> blob with the expected area -> centroid by pixel counting (moments).
  3. Geometry: back-project the ball centroid and intersect with the plane z = r_ball in the
     plate frame. Exact w.r.t. parallax (ball is 20 mm above the plate) and plate tilt.
Velocity: finite differences of plate-frame positions + EMA (identical to the training env).

Plate frame: origin = plate top center, +x toward the X servo, +y toward the Y servo, +z up.
"""
from dataclasses import dataclass, field
import numpy as np
import cv2


@dataclass
class VisionConfig:
    width: int = 768
    height: int = 432
    fovy_deg: float = 67.0            # nominal; replace K/dist with a checkerboard calibration
    K: np.ndarray = None
    dist: np.ndarray = None
    plate_half: float = 0.125         # m, outer edge
    border: float = 0.004             # m, dark border width (engrave / tape)
    ball_r: float = 0.020
    ball: str = "orange"              # "orange" | "white"
    downscale: int = 2               # keep the border >= ~2 px after downscaling
    # orientation: reference pixel position of each plate corner, in plate-corner order
    # [(+a,+a), (+a,-a), (-a,-a), (-a,+a)]; set by calibrate_orientation()
    ref_corners: np.ndarray = None

    def __post_init__(self):
        if self.K is None:
            fy = (self.height / 2) / np.tan(np.radians(self.fovy_deg) / 2)
            self.K = np.array([[fy, 0, self.width / 2], [0, fy, self.height / 2], [0, 0, 1.0]])
        if self.dist is None:
            self.dist = np.zeros(5)

    @property
    def inner(self):                  # plate-frame half size of the bright interior
        return self.plate_half - self.border

    def object_corners(self):
        a = self.inner
        return np.array([[a, a, 0], [a, -a, 0], [-a, -a, 0], [-a, a, 0]], np.float64)


class PlateBallTracker:
    def __init__(self, cfg: VisionConfig):
        self.cfg = cfg
        self.rvec = self.tvec = None
        self.corners = None
        self.ball_px = None
        self.ball_px_vel = np.zeros(2)
        self.ball_xy = None
        self.lost = 0
        self.frame_i = 0
        self.plate_s_p5 = 45.0          # 5th-percentile plate saturation (auto-updated)
        self.stats = dict(plate_ok=0, plate_fail=0, ball_ok=0, ball_fail=0)

    # ------------------------------------------------------------------ plate
    def _find_plate_corners(self, gray):
        c, s = self.cfg, self.cfg.downscale
        small = cv2.resize(gray, (c.width // s, c.height // s), interpolation=cv2.INTER_AREA)
        _, bw = cv2.threshold(small, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
        contours, _ = cv2.findContours(bw, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
        h, w = small.shape
        prev = None if self.corners is None else (self.corners + 0.5) / s - 0.5
        best, best_score = None, -np.inf
        for cnt in contours:
            area = cv2.contourArea(cnt)
            if area < 0.08 * w * h:
                continue
            x, y, bw_, bh_ = cv2.boundingRect(cnt)
            if x <= 1 or y <= 1 or x + bw_ >= w - 1 or y + bh_ >= h - 1:
                continue                                   # touches the image edge: background, not plate
            hull = cv2.convexHull(cnt)                    # ball/shadow nicks don't matter
            approx = cv2.approxPolyDP(hull, 0.03 * cv2.arcLength(hull, True), True)
            if len(approx) != 4:
                continue
            fill = area / max(cv2.contourArea(approx), 1)  # quad-ness
            if fill < 0.85:
                continue
            q = approx.reshape(4, 2).astype(np.float32)
            if prev is not None:                           # temporal continuity: closest to last plate
                score = -np.mean(np.min(np.linalg.norm(q[:, None] - prev[None], axis=2), axis=1))
            else:
                score = area
            if score > best_score:
                best, best_score = approx.reshape(4, 2).astype(np.float32), score
        if best is None:
            return None
        pts = (best + 0.5) * s - 0.5
        # refine at full resolution
        pts = cv2.cornerSubPix(gray, pts.reshape(-1, 1, 2), (5, 5), (-1, -1),
                               (cv2.TERM_CRITERIA_EPS + cv2.TERM_CRITERIA_MAX_ITER, 20, 0.05)).reshape(4, 2)
        return pts

    def _order(self, pts):
        """Assign detected corners to plate corners using the calibrated reference positions."""
        ref = self.cfg.ref_corners
        if ref is None:
            raise RuntimeError("run calibrate_orientation() first (cfg.ref_corners is None)")
        d = np.linalg.norm(ref[:, None, :] - pts[None, :, :], axis=2)   # 4x4
        order = np.full(4, -1)
        for _ in range(4):
            i, j = np.unravel_index(np.argmin(d), d.shape)
            order[i] = j; d[i, :] = np.inf; d[:, j] = np.inf
        return pts[order]

    def _update_pose(self, gray):
        pts = self._find_plate_corners(gray)
        if pts is None:
            self.stats["plate_fail"] += 1
            return self.rvec is not None                  # keep last pose
        pts = self._order(pts)
        flags = cv2.SOLVEPNP_IPPE if self.rvec is None else cv2.SOLVEPNP_ITERATIVE
        ok, rvec, tvec = cv2.solvePnP(self.cfg.object_corners(), pts, self.cfg.K, self.cfg.dist,
                                      rvec=None if self.rvec is None else self.rvec.copy(),
                                      tvec=None if self.tvec is None else self.tvec.copy(),
                                      useExtrinsicGuess=self.rvec is not None, flags=flags)
        if not ok:
            self.stats["plate_fail"] += 1
            return self.rvec is not None
        self.rvec, self.tvec, self.corners = rvec, tvec, pts
        self.stats["plate_ok"] += 1
        return True

    # ------------------------------------------------------------------ ball
    def _ball_mask(self, bgr_roi):
        hsv = cv2.cvtColor(bgr_roi, cv2.COLOR_BGR2HSV)
        if self.cfg.ball == "orange":
            # orange: saturated, hue ~ 0-25 (OpenCV 0-180); birch is hue ~18 but much less saturated
            return cv2.inRange(hsv, (0, 170, 70), (25, 255, 255))
        # white: much less saturated than the least-saturated (glare) plate pixels, and not dark.
        # Threshold adapts to the measured plate colour; closing fills the shaded side of the ball.
        s_max = int(np.clip(self.plate_s_p5 - 15, 12, 40))
        m = cv2.inRange(hsv, (0, 0, 120), (180, s_max, 255))
        return cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5, 5), np.uint8))

    def _update_plate_stats(self, bgr):
        """Every 30 frames: saturation statistics of the plate interior (low-res, cheap)."""
        if self.corners is None or self.frame_i % 30:
            return
        s = 4
        small = cv2.resize(bgr, (self.cfg.width // s, self.cfg.height // s), interpolation=cv2.INTER_AREA)
        mask = np.zeros(small.shape[:2], np.uint8)
        cv2.fillConvexPoly(mask, (self.corners / s).astype(np.int32), 255)
        sat = cv2.cvtColor(small, cv2.COLOR_BGR2HSV)[..., 1][mask > 0]
        if sat.size > 50:
            self.plate_s_p5 = float(np.percentile(sat, 5))

    def _expected_r_px(self):
        if self.tvec is None:
            return 20.0
        return self.cfg.K[1, 1] * self.cfg.ball_r / max(float(self.tvec.ravel()[2]), 0.05)

    def _find_ball(self, bgr, dt):
        c = self.cfg
        rpx = self._expected_r_px()
        if self.ball_px is not None and self.lost < 3:
            pred = self.ball_px + self.ball_px_vel * dt
            half = int(2.5 * rpx + np.linalg.norm(self.ball_px_vel) * dt)
            x0, y0 = int(max(pred[0] - half, 0)), int(max(pred[1] - half, 0))
            x1, y1 = int(min(pred[0] + half, c.width)), int(min(pred[1] + half, c.height))
        elif self.corners is not None:                    # search the whole plate
            x0, y0 = np.maximum(self.corners.min(0).astype(int) - 2, 0)
            x1, y1 = np.minimum(self.corners.max(0).astype(int) + 2, [c.width, c.height])
        else:
            x0, y0, x1, y1 = 0, 0, c.width, c.height
        if x1 - x0 < 4 or y1 - y0 < 4:
            return None
        mask = self._ball_mask(bgr[y0:y1, x0:x1])
        n, lab, st, cen = cv2.connectedComponentsWithStats(mask, connectivity=8)
        if n <= 1:
            return None
        exp_area = np.pi * rpx ** 2
        areas = st[1:, cv2.CC_STAT_AREA]
        ok = (areas > 0.25 * exp_area) & (areas < 2.5 * exp_area)
        if not ok.any():
            return None
        k = 1 + np.argmin(np.where(ok, np.abs(areas - exp_area), np.inf))
        # centroid by pixel counting (first moments / zeroth moment) of the chosen blob
        return np.array([cen[k][0] + x0, cen[k][1] + y0])

    # ------------------------------------------------------------------ geometry
    def _pixel_to_plate(self, uv):
        """Intersect the camera ray through uv with the plane z = r_ball (plate frame)."""
        R, _ = cv2.Rodrigues(self.rvec)
        t = self.tvec.reshape(3)
        n = cv2.undistortPoints(uv.reshape(1, 1, 2).astype(np.float64), self.cfg.K, self.cfg.dist).reshape(2)
        ray_c = np.array([n[0], n[1], 1.0])
        # camera center and ray in plate frame
        C = -R.T @ t
        d = R.T @ ray_c
        s = (self.cfg.ball_r - C[2]) / d[2]
        P = C + s * d
        return P[:2]

    # ------------------------------------------------------------------ public
    def process(self, bgr, dt):
        """bgr: HxWx3 uint8 frame. dt: seconds since previous frame. Returns ball xy (m) or None."""
        gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
        self.frame_i += 1
        if not self._update_pose(gray):
            return None
        if self.cfg.ball == "white":
            self._update_plate_stats(bgr)
        px = self._find_ball(bgr, dt)
        if px is None:
            self.lost += 1; self.stats["ball_fail"] += 1
            return None
        if self.ball_px is not None and self.lost == 0:
            self.ball_px_vel = 0.5 * self.ball_px_vel + 0.5 * (px - self.ball_px) / max(dt, 1e-3)
        self.ball_px, self.lost = px, 0
        self.ball_xy = self._pixel_to_plate(px)
        self.stats["ball_ok"] += 1
        return self.ball_xy

    def plate_tilt(self):
        """Plate tilt about camera-aligned axes (rad), handy for measuring real servo->plate response."""
        if self.rvec is None:
            return None
        R, _ = cv2.Rodrigues(self.rvec)
        nrm = R[:, 2]                                   # plate normal in camera frame
        return np.arctan2(nrm[0], -nrm[2]), np.arctan2(nrm[1], -nrm[2])

    def draw(self, bgr):
        out = bgr.copy()
        if self.corners is not None:
            cv2.polylines(out, [self.corners.astype(np.int32)], True, (0, 255, 0), 1, cv2.LINE_AA)
            cv2.circle(out, tuple(self.corners[0].astype(int)), 5, (255, 0, 255), -1)   # (+a,+a)
        if self.rvec is not None:                       # plate axes at the center
            pts, _ = cv2.projectPoints(np.array([[0, 0, 0], [0.06, 0, 0], [0, 0.06, 0]], np.float64),
                                       self.rvec, self.tvec, self.cfg.K, self.cfg.dist)
            p = pts.reshape(-1, 2).astype(int)
            cv2.arrowedLine(out, tuple(p[0]), tuple(p[1]), (0, 0, 255), 2, tipLength=0.2)
            cv2.arrowedLine(out, tuple(p[0]), tuple(p[2]), (255, 0, 0), 2, tipLength=0.2)
        if self.ball_px is not None and self.lost == 0:
            cv2.drawMarker(out, tuple(self.ball_px.astype(int)), (255, 255, 255), cv2.MARKER_CROSS, 14, 2)
            if self.ball_xy is not None:
                txt = f"x={self.ball_xy[0]*1000:+6.1f} y={self.ball_xy[1]*1000:+6.1f} mm"
                cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 0, 0), 4, cv2.LINE_AA)
                cv2.putText(out, txt, (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
        return out


def calibrate_orientation(cfg, corners_xpos, corners_xneg, corners_ypos, corners_yneg):
    """
    Figure out which detected corner is which plate corner, from 4 still frames:
    servo X at +30 deg / -30 deg, then servo Y at +30 / -30 (raising the +x / +y edge).
    The edge that rises toward the camera grows in the image. Each argument: 4x2 corner array
    (any order) as returned by PlateBallTracker._find_plate_corners. Sets cfg.ref_corners.
    """
    def ordered(p):                                     # stable order around centroid
        c = p.mean(0); return p[np.argsort(np.arctan2(p[:, 1] - c[1], p[:, 0] - c[0]))]
    base = ordered(np.mean([ordered(corners_xpos), ordered(corners_xneg),
                            ordered(corners_ypos), ordered(corners_yneg)], axis=0))

    def match(p):
        p = ordered(p); shift = np.argmin([np.linalg.norm(np.roll(p, k, 0) - base) for k in range(4)])
        return np.roll(p, shift, 0)

    def edge_growth(pos, neg):
        P, N = match(pos), match(neg)
        L = lambda q: np.linalg.norm(q - np.roll(q, -1, 0), axis=1)   # edge i = corner i -> i+1
        return L(P) - L(N)
    ex = int(np.argmax(edge_growth(corners_xpos, corners_xneg)))     # +x edge index
    ey = int(np.argmax(edge_growth(corners_ypos, corners_yneg)))     # +y edge index
    ends = lambda e: {e, (e + 1) % 4}
    shared = (ends(ex) & ends(ey))
    if len(shared) != 1:
        raise RuntimeError(f"+x edge {ex} and +y edge {ey} are not adjacent; check servo signs")
    pp = shared.pop()
    pm = (ends(ex) - {pp}).pop()                         # (+a,-a): other end of +x edge
    mp = (ends(ey) - {pp}).pop()                         # (-a,+a): other end of +y edge
    mm = ({0, 1, 2, 3} - {pp, pm, mp}).pop()
    cfg.ref_corners = base[[pp, pm, mm, mp]].astype(np.float64)
    return cfg.ref_corners
