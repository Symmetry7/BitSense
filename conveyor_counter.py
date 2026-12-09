"""
Real-time conveyor belt counter (Guardex AI - Task 1)

Gives three live numbers from a fixed, angled CCTV-style camera:
  1. how many objects have passed a count line
  2. the speed of each object (cm/s)
  3. the speed of the belt itself (cm/s), measured from marks on the belt edge

No deep-learning model: classic OpenCV (colour segmentation + tracking), so it
runs on a small edge CPU (Raspberry Pi / Jetson class).

Usage:
  python conveyor_counter.py --video videos/clip1.mp4 --out output/clip1_out.mp4
  python conveyor_counter.py --video 0 --show          # live camera
"""
import argparse
import csv
import time

import cv2
import numpy as np

PROC_W, PROC_H = 960, 540          # processing resolution (CCTV-like, fast)
MARK_SPACING_CM = 10.0             # distance between red tape marks on the belt edge


# --------------------------------------------------------------------------
# Colour masks
# --------------------------------------------------------------------------
def red_mask(hsv):
    """Red tape marks on the belt edge."""
    h, s, v = cv2.split(hsv)
    m = (((h <= 8) | (h >= 165)) & (s >= 110) & (v >= 60)).astype(np.uint8) * 255
    return cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))


def learn_belt_hue(hsv):
    """Belt colour = most common saturated hue in the frame (belt fills most of it)."""
    h, s, v = cv2.split(hsv)
    sel = (s > 100) & (v > 60) & (h > 10) & (h < 160)
    hist = np.bincount(h[sel].ravel(), minlength=180)
    return int(np.argmax(hist))


def learn_belt_sat_val(hsv, hue):
    """Typical saturation and brightness of the belt cloth."""
    h, s, v = cv2.split(hsv)
    sel = (np.abs(h.astype(int) - hue) <= 2) & (s > 100) & (v > 60)
    if not sel.any():
        return 180.0, 170.0
    return float(np.median(s[sel])), float(np.median(v[sel]))


class BeltColour:
    """Belt colour model in HSV. Hue is stable when the light changes, so the mask
    keys mainly on hue + saturation; the brightness floor is relative to the belt's
    own (slowly adapting) brightness, so it follows the lighting."""

    def __init__(self, hue, sat=180.0, val=170.0):
        self.hue = float(hue)
        self.min_sat = max(80.0, 0.6 * sat)     # pale table/wall are less saturated
        self.val = float(val)                   # belt brightness (tracks lighting)

    def mask(self, hsv):
        h, s, v = cv2.split(hsv)
        lo, hi = self.hue - 8, self.hue + 13
        # very dark olive pixels are dark objects (or deep shadow), not belt cloth
        m = ((h >= lo) & (h <= hi) & (s >= self.min_sat) & (v >= 0.35 * self.val))
        # woven stripes / bright greenish threads of the belt itself (not dark objects)
        m |= (h > hi) & (h <= self.hue + 22) & (s >= 90) & (v >= 110)
        # adapt slowly to drift (auto-exposure, lamp colour)
        if m.sum() > 1000:
            self.hue = 0.98 * self.hue + 0.02 * float(np.median(h[m]))
            self.val = 0.95 * self.val + 0.05 * float(np.median(v[m]))   # follows light changes
        return m.astype(np.uint8) * 255


# --------------------------------------------------------------------------
# Calibration: image point -> position along the belt in cm
# --------------------------------------------------------------------------
def tape_centroids(hsv, min_area=25):
    n, lab, stats, cents = cv2.connectedComponentsWithStats(red_mask(hsv))
    return np.array([cents[i] for i in range(1, n)
                     if stats[i, cv2.CC_STAT_AREA] >= min_area], dtype=np.float32)


def detect_cross_line(hsv, belt_hue):
    """The woven stripe across the cloth: a straight line perpendicular to the
    belt direction. Returns (point, direction) or None."""
    h, s, v = cv2.split(hsv)
    on_belt = (np.abs(h.astype(int) - belt_hue) <= 3) & (s > 100)
    belt_v = float(np.median(v[on_belt])) if on_belt.any() else 180.0
    # stripe = a bit greener and darker than the belt cloth
    m = ((h >= belt_hue + 4) & (h <= belt_hue + 20) & (s >= 110) & (v >= 45)
         & (v <= belt_v - 12)).astype(np.uint8) * 255
    n, lab, stats, _ = cv2.connectedComponentsWithStats(m)
    best = None
    for i in range(1, n):
        x, y, w, hh, a = stats[i]
        if hh > 0.3 * m.shape[0] and a > 300 and a < 0.25 * w * hh \
                and (best is None or hh > stats[best][3]):
            best = i
    if best is None:
        return None
    ys, xs = np.where(lab == best)
    vx, vy, x0, y0 = cv2.fitLine(np.column_stack([xs, ys]).astype(np.float32),
                                 cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
    return np.array([x0, y0]), np.array([vx, vy])


def intersect_lines(lines):
    """Least-squares intersection point of several 2D lines (p, d)."""
    A, b = np.zeros((2, 2)), np.zeros(2)
    for p, d in lines:
        n = np.array([-d[1], d[0]])
        A += np.outer(n, n)
        b += n * (n @ p)
    if np.linalg.cond(A) > 1e6:
        return None
    return np.linalg.solve(A, b)


class BeltCalibration:
    """
    Maps any image point to 'u' = its position along the belt in cm.

    - The red tape marks (10 cm apart) define a far-edge line with a known cm
      scale along it.
    - Lines across the belt meet at a vanishing point V (perspective). We get V
      from the cloth stripe seen at different moments while the belt moves.
    - For a point p, the line V->p is the belt-perpendicular through p; where it
      hits the far edge tells us p's along-belt position in cm.
    This handles the off-angle camera: objects near and far get the same scale.
    """

    def __init__(self, edge_p, edge_d, s_marks, cm_marks, vp, perp_dir):
        self.p0, self.d = edge_p, edge_d
        self.s_marks, self.cm_marks = s_marks, cm_marks
        self.vp, self.perp_dir = vp, perp_dir

    @classmethod
    def from_frames(cls, frames, belt_hue):
        hsv0 = cv2.cvtColor(frames[0], cv2.COLOR_BGR2HSV)
        c = tape_centroids(hsv0)
        if len(c) < 4:
            raise RuntimeError("Calibration failed: fewer than 4 tape marks visible")
        # fit the tape line, then drop red blobs that are not on it (other red things)
        for _ in range(2):
            vx, vy, x0, y0 = cv2.fitLine(c, cv2.DIST_HUBER, 0, 0.01, 0.01).ravel()
            off = np.abs((c[:, 0] - x0) * vy - (c[:, 1] - y0) * vx)
            c = c[off < max(6.0, 2.5 * np.median(off))]
        d = np.array([vx, vy])
        if d[0] < 0:
            d = -d
        p0 = np.array([x0, y0])
        s = np.sort((c - p0) @ d)
        # drop blobs too close to a neighbour (a mark split in two, or junk)
        ref = np.median(np.diff(s))
        keep = [s[0]]
        for v in s[1:]:
            if v - keep[-1] > 0.5 * ref:
                keep.append(v)
        s = np.array(keep)
        # assign cm to each mark, tolerating a missing/occluded mark
        cm = [0.0]
        ref = np.median(np.diff(s))
        for i in range(1, len(s)):
            k = max(1, int(round((s[i] - s[i - 1]) / ref)))
            cm.append(cm[-1] + k * MARK_SPACING_CM)
            ref = 0.7 * ref + 0.3 * (s[i] - s[i - 1]) / k   # spacing shrinks with distance
        # vanishing point of the across-belt direction
        lines = [ln for ln in (detect_cross_line(cv2.cvtColor(f, cv2.COLOR_BGR2HSV), belt_hue)
                               for f in frames) if ln is not None]
        vp, perp = None, np.array([0.0, 1.0])
        if len(lines) >= 2:
            xs = [(p + d_ * ((PROC_H / 2 - p[1]) / d_[1]))[0] for p, d_ in lines]
            if max(xs) - min(xs) > 80:            # stripe moved enough to triangulate
                vp = intersect_lines(lines)
        if vp is None and lines:                  # fall back: parallel projection
            dd = np.mean([d_ if d_[1] > 0 else -d_ for _, d_ in lines], axis=0)
            perp = dd / np.linalg.norm(dd)
        return cls(p0, d, s, np.array(cm), vp, perp)

    def on_tape_line(self, pts, tol=12.0):
        """Keep only red blobs that sit on the tape line (not red labels on products)."""
        if len(pts) == 0:
            return pts
        off = np.abs((pts[:, 0] - self.p0[0]) * self.d[1] - (pts[:, 1] - self.p0[1]) * self.d[0])
        return pts[off < tol]

    def u(self, pts):
        """Along-belt cm for an array of image points (N,2)."""
        pts = np.atleast_2d(np.asarray(pts, dtype=np.float64))
        if self.vp is not None:
            dirs = self.vp - pts
        else:
            dirs = np.tile(self.perp_dir, (len(pts), 1))
        # solve pts + a*dirs = p0 + t*d  for t
        out = np.empty(len(pts))
        for i, (p, q) in enumerate(zip(pts, dirs)):
            M = np.array([[self.d[0], -q[0]], [self.d[1], -q[1]]])
            t, _ = np.linalg.solve(M, p - self.p0)
            out[i] = self._s_to_cm(t)
        return out

    def px_per_cm(self, pt):
        """Local image scale along the belt at an image point."""
        x, y = pt
        du = abs(self.u([[x + 5.0, y]])[0] - self.u([[x - 5.0, y]])[0])
        return 10.0 / max(du, 1e-3)

    @property
    def outside_mask(self):
        """Pixels above the tape line (+ a small margin): never belt, never objects."""
        if not hasattr(self, "_outside"):
            yy, xx = np.mgrid[0:PROC_H, 0:PROC_W]
            # signed distance from the far-edge line; negative = above it
            n = np.array([-self.d[1], self.d[0]])
            if n[1] < 0:
                n = -n
            dist = (xx - self.p0[0]) * n[0] + (yy - self.p0[1]) * n[1]
            self._outside = (dist < 10).astype(np.uint8)   # includes the tape squares
        return self._outside

    def _s_to_cm(self, t):
        s, cm = self.s_marks, self.cm_marks
        if t < s[0]:
            return cm[0] + (t - s[0]) * (cm[1] - cm[0]) / (s[1] - s[0])
        if t > s[-1]:
            return cm[-1] + (t - s[-1]) * (cm[-1] - cm[-2]) / (s[-1] - s[-2])
        return float(np.interp(t, s, cm))

    def image_point(self, u_cm, toward_y):
        """Image line for along-belt position u_cm: far-edge point and a point
        further down the same belt-perpendicular (for drawing the count line)."""
        t = float(np.interp(u_cm, self.cm_marks, self.s_marks))
        a = self.p0 + t * self.d
        if self.vp is not None:
            dirn = a - self.vp
        else:
            dirn = self.perp_dir.copy()
        dirn = dirn / np.linalg.norm(dirn)
        if dirn[1] < 0:
            dirn = -dirn
        b = a + dirn * ((toward_y - a[1]) / dirn[1])
        return tuple(int(v) for v in a), tuple(int(v) for v in b)


# --------------------------------------------------------------------------
# Object detection
# --------------------------------------------------------------------------
def fill_holes_mask(belt, outside=None):
    """Objects = non-belt regions fully surrounded by belt.
    `outside` marks pixels that can never be belt (above the tape line)."""
    closed = cv2.morphologyEx(belt, cv2.MORPH_CLOSE, np.ones((9, 9), np.uint8))
    if outside is not None:
        closed[outside > 0] = 0
    # keep only the belt itself (largest region) - ignores walls/floor of similar colour
    n, lab, stats, _ = cv2.connectedComponentsWithStats(closed)
    if n > 1:
        big = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
        closed = (lab == big).astype(np.uint8) * 255
    inv = cv2.bitwise_not(closed)
    pad = cv2.copyMakeBorder(inv, 1, 1, 1, 1, cv2.BORDER_CONSTANT, value=255)
    ff = pad.copy()
    mask = np.zeros((pad.shape[0] + 2, pad.shape[1] + 2), np.uint8)
    cv2.floodFill(ff, mask, (0, 0), 0)        # remove everything connected to outside
    return ff[1:-1, 1:-1]


def split_touching(blob_mask, frame_crop):
    """Split a blob containing touching objects using distance-transform peaks
    + watershed. Returns a list of masks (one per object)."""
    # one object is (nearly) convex; two touching objects leave a 'waist'
    cnts, _ = cv2.findContours(blob_mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    c = max(cnts, key=cv2.contourArea)
    solidity = cv2.contourArea(c) / max(1.0, cv2.contourArea(cv2.convexHull(c)))
    if solidity > 0.95:
        return [blob_mask]
    dist = cv2.distanceTransform(blob_mask, cv2.DIST_L2, 5)
    peaks = (dist >= 0.7 * dist.max()).astype(np.uint8)
    n, plab = cv2.connectedComponents(peaks)
    if n - 1 <= 1:
        return [blob_mask]
    # each part must be a real lump, not a small bump on one object
    sizes = [dist[plab == k].max() for k in range(1, n)]
    if sorted(sizes)[-2] < 0.8 * dist.max():
        return [blob_mask]
    markers = plab.astype(np.int32) + 1
    markers[(blob_mask > 0) & (peaks == 0)] = 0      # unknown region
    markers[blob_mask == 0] = 1                       # background
    cv2.watershed(frame_crop, markers)
    parts = []
    for k in range(2, n + 1):
        m = ((markers == k) & (blob_mask > 0)).astype(np.uint8) * 255
        if m.sum() > 0:
            parts.append(m)
    return parts


def detect_objects(frame, hsv, belt_colour, calib, min_cm2, max_cm2):
    belt = belt_colour.mask(hsv)
    holes = fill_holes_mask(belt, calib.outside_mask)
    min_area = 80                                   # px, just removes noise
    # bridge thin horizontal belt-coloured gaps inside one object (e.g. a golden lid
    # label), using a tall narrow kernel so the 'waist' between two objects stays open
    holes = cv2.morphologyEx(holes, cv2.MORPH_CLOSE, np.ones((7, 3), np.uint8))
    holes = cv2.morphologyEx(holes, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, stats, _ = cv2.connectedComponentsWithStats(holes)
    dets = []
    for i in range(1, n):
        x, y, w, h, a = stats[i]
        if a < min_area:
            continue
        # size in real units: pixels per cm at this spot (perspective-aware)
        ppc = calib.px_per_cm((x + w / 2.0, y + h - 1))
        area_cm2 = a / (ppc * ppc)
        if area_cm2 < min_cm2 or area_cm2 > max_cm2:
            continue
        if (h > 3.5 * w or w > 3.5 * h) and min(w, h) < 25:
            continue                  # thin line: belt stripe / crease, not an object
        blob = (lab[y:y + h, x:x + w] == i).astype(np.uint8) * 255
        # fill holes inside the object (printed labels can look like belt colour)
        cnts, _ = cv2.findContours(blob, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        blob = cv2.drawContours(np.zeros_like(blob), cnts, -1, 255, -1)
        parts = split_touching(blob, frame[y:y + h, x:x + w])
        for part in parts:
            pa = int(cv2.countNonZero(part))
            if pa < 0.5 * min_cm2 * ppc * ppc:
                continue
            px, py, pw, ph = cv2.boundingRect(part)
            mm = cv2.moments(part)
            cx, cy = x + mm["m10"] / mm["m00"], y + mm["m01"] / mm["m00"]
            # ground point = bottom-middle of the object: it touches the belt, so it has
            # no height parallax (the centre sits higher and looks faster to an angled camera)
            gx, gy = x + px + pw / 2.0, y + py + ph - 1
            dets.append({"bbox": (x + px, y + py, pw, ph), "c": (cx, cy), "g": (gx, gy), "area": pa,
                         "split": len(parts) > 1})
    return merge_fragments(dets), belt


def merge_fragments(dets):
    """A belt-coloured lid or label can cut one object into two pieces lying one
    above the other with a thin belt-coloured gap. Merge such stacked pieces.
    Pieces that came from splitting touching objects are never re-merged."""
    dets = sorted(dets, key=lambda d: -d["area"])
    out = []
    for d in dets:
        x, y, w, h = d["bbox"]
        host = None
        for o in out:
            ox, oy, ow, oh = o["bbox"]
            gap_x = max(ox - (x + w), x - (ox + ow))
            gap_y = max(oy - (y + h), y - (oy + oh))
            x_overlap = min(x + w, ox + ow) - max(x, ox)
            if (not d["split"] and not o["split"] and d["area"] < 0.8 * o["area"]
                    and gap_x < 6 and gap_y < 10 and x_overlap > 0.6 * min(w, ow)):
                host = o
                break
        if host is None:
            out.append(d)
            continue
        ox, oy, ow, oh = host["bbox"]
        nx, ny = min(x, ox), min(y, oy)
        host["bbox"] = (nx, ny, max(x + w, ox + ow) - nx, max(y + h, oy + oh) - ny)
        bx, by, bw, bh = host["bbox"]
        host["g"] = (bx + bw / 2.0, by + bh - 1)
        host["area"] += d["area"]
    return out


# --------------------------------------------------------------------------
# Belt speed from the tape marks
# --------------------------------------------------------------------------
class BeltSpeed:
    def __init__(self, fps):
        self.fps = fps
        self.prev_u = None
        self.hist = []             # per-frame displacement (cm)
        self.speed = 0.0           # signed cm/s
        self.still_frames = 0

    def update(self, u_marks):
        du = None
        if self.prev_u is not None and len(u_marks) and len(self.prev_u):
            diffs = []
            for u in u_marks:
                j = np.argmin(np.abs(self.prev_u - u))
                dd = u - self.prev_u[j]
                if abs(dd) < 0.45 * MARK_SPACING_CM:
                    diffs.append(dd)
            if diffs:
                du = float(np.median(diffs))
        self.prev_u = np.array(u_marks)
        self.hist.append(0.0 if du is None else du)
        self.hist = self.hist[-int(self.fps):]               # last 1 second
        self.speed = float(np.mean(self.hist[-int(self.fps * 0.5):])) * self.fps
        self.still_frames = self.still_frames + 1 if abs(self.speed) < 0.8 else 0
        return self.per_frame()

    def per_frame(self):
        return float(np.median(self.hist[-5:])) if self.hist else 0.0

    @property
    def stopped(self):
        return self.still_frames > self.fps * 0.4


# --------------------------------------------------------------------------
# Tracking + counting
# --------------------------------------------------------------------------
class Track:
    _next = 1

    def __init__(self, det, u, t):
        self.id = Track._next
        Track._next += 1
        self.det, self.u, self.y = det, u, det["c"][1]
        self.hist = [(t, u)]          # (time, along-belt cm) history
        self.missed = 0
        self.age = 1
        self.counted = False

    def update(self, det, u, t):
        self.det, self.u, self.y = det, u, det["c"][1]
        self.hist = (self.hist + [(t, u)])[-20:]
        self.age += 1
        self.missed = 0

    def speed(self):
        if len(self.hist) < 6:
            return None
        t = np.array([h[0] for h in self.hist])
        u = np.array([h[1] for h in self.hist])
        return float(np.polyfit(t - t[0], u, 1)[0])


def iou(a, b):
    ax, ay, aw, ah = a
    bx, by, bw, bh = b
    ix = max(0, min(ax + aw, bx + bw) - max(ax, bx))
    iy = max(0, min(ay + ah, by + bh) - max(ay, by))
    inter = ix * iy
    return inter / float(aw * ah + bw * bh - inter + 1e-6)


class Tracker:
    def __init__(self, line_u, max_missed):
        self.tracks = []
        self.line_u = line_u
        self.max_missed = max_missed
        self.count = 0
        self.events = []

    def step(self, dets, us, t, belt_du, belt_dir):
        # predict with the belt motion (objects ride on the belt; works when it stops too)
        preds = [tr.u + belt_du for tr in self.tracks]
        pairs = []
        for ti, tr in enumerate(self.tracks):
            for di, (d, u) in enumerate(zip(dets, us)):
                du, dy = abs(u - preds[ti]), abs(d["c"][1] - tr.y)
                ov = iou(d["bbox"], tr.det["bbox"])
                if ov > 0.2:                       # same place as before: same object,
                    pairs.append((0.1 * du * (1 - ov), ti, di))   # even if its shape changed
                elif du < 6.0 and dy < 60:
                    pairs.append((du + 0.05 * dy, ti, di))
        pairs.sort()
        used_t, used_d = set(), set()
        for _, ti, di in pairs:
            if ti in used_t or di in used_d:
                continue
            used_t.add(ti)
            used_d.add(di)
            tr = self.tracks[ti]
            tr.update(dets[di], us[di], t)
            self._check_cross(tr, t, belt_dir)
        for ti, tr in enumerate(self.tracks):
            if ti not in used_t:
                tr.missed += 1
                tr.u += belt_du            # coast along with the belt
        self.tracks = [tr for tr in self.tracks if tr.missed <= self.max_missed]
        for di, (d, u) in enumerate(zip(dets, us)):
            if di not in used_d:
                self.tracks.append(Track(d, u, t))

    def _check_cross(self, tr, t, belt_dir):
        if tr.counted or belt_dir == 0:
            return
        # smoothed position: one jumpy frame (shape change) should not decide
        us = [h[1] for h in tr.hist[-4:]]
        if len(us) < 4:
            return
        a = (np.mean(us[:-1]) - self.line_u) * belt_dir
        b = (np.mean(us[1:]) - self.line_u) * belt_dir
        if a < 0 <= b:                     # crossed the line in the belt direction
            self._count(tr, t)

    def _count(self, tr, t):
        tr.counted = True
        self.count += 1
        sp = tr.speed()
        self.events.append({"time_s": round(t, 2), "object_id": tr.id, "count": self.count,
                            "object_speed_cm_s": None if sp is None else round(abs(sp), 1),
                            "u": tr.u, "y": tr.y})


# --------------------------------------------------------------------------
# Drawing
# --------------------------------------------------------------------------
def draw(frame, tracker, belt, calib, fps_proc, belt_speed_cm_s, dark=False):
    out = frame.copy()
    a, b = calib.image_point(tracker.line_u, PROC_H - 1)
    cv2.line(out, a, b, (0, 0, 255), 2)
    cv2.putText(out, "COUNT LINE", (a[0] + 5, a[1] + 40), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 255), 2)
    for tr in tracker.tracks:
        if dark or tr.missed or tr.age < 3:
            continue
        x, y, w, h = tr.det["bbox"]
        col = (0, 200, 0) if tr.counted else (255, 160, 0)
        cv2.rectangle(out, (x, y), (x + w, y + h), col, 2)
        sp = tr.speed()
        label = f"#{tr.id} " + ("--" if sp is None else f"{abs(sp):.1f} cm/s")
        # object clearly slower/faster than the belt for a while -> slipping or stuck
        if sp is not None and tr.age > 20 and not belt.stopped and abs(belt_speed_cm_s) > 1.0 \
                and abs(abs(sp) - abs(belt_speed_cm_s)) > max(3.0, 0.6 * abs(belt_speed_cm_s)):
            label += " SLIP?"
        cv2.putText(out, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 3)
        cv2.putText(out, label, (x, y - 6), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1)
    # dashboard
    cv2.rectangle(out, (0, 0), (PROC_W, 38), (30, 30, 30), -1)
    status = "STOPPED" if belt.stopped else "RUNNING"
    scol = (0, 0, 255) if belt.stopped else (0, 220, 0)
    if dark:
        status, scol = "LOW LIGHT", (0, 165, 255)
    cv2.putText(out, f"COUNT: {tracker.count}", (10, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(out, f"BELT: {abs(belt_speed_cm_s):.1f} cm/s", (220, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2)
    cv2.putText(out, status, (520, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.8, scol, 2)
    cv2.putText(out, f"{fps_proc:.0f} FPS", (840, 27), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (200, 200, 200), 1)
    return out


# --------------------------------------------------------------------------
# Main loop
# --------------------------------------------------------------------------
def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="video file or camera index")
    ap.add_argument("--out", help="save annotated video here")
    ap.add_argument("--csv", help="save count events here")
    ap.add_argument("--show", action="store_true", help="show a live window")
    ap.add_argument("--start", type=float, default=0.0, help="skip first N seconds")
    ap.add_argument("--line", type=float, default=0.3,
                    help="count line position along the far edge (0=left, 1=right of frame)")
    ap.add_argument("--min-cm2", type=float, default=8.0, help="smallest object (top-view area, cm^2)")
    ap.add_argument("--max-cm2", type=float, default=900.0, help="largest object (cm^2)")
    ap.add_argument("--calib-seconds", type=float, default=12.0,
                    help="seconds of video used to find the stripe for perspective")
    args = ap.parse_args()

    src = int(args.video) if args.video.isdigit() else args.video
    cap = cv2.VideoCapture(src)
    fps = cap.get(cv2.CAP_PROP_FPS) or 30.0
    if args.start:
        cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)

    # ---- warm-up: learn belt colour and calibrate from the first seconds ----
    calib_frames = []
    n_cal = int(fps * args.calib_seconds)
    for i in range(n_cal):
        ok, f = cap.read()
        if not ok:
            break
        if i % int(fps / 2) == 0:
            calib_frames.append(cv2.resize(f, (PROC_W, PROC_H)))
    hsv0 = cv2.cvtColor(calib_frames[0], cv2.COLOR_BGR2HSV)
    hue = learn_belt_hue(hsv0)
    belt_colour = BeltColour(hue, *learn_belt_sat_val(hsv0, hue))
    calib = BeltCalibration.from_frames(calib_frames, hue)
    print(f"belt hue={hue} min_sat={belt_colour.min_sat:.0f}  tape marks={len(calib.s_marks)}  "
          f"vanishing point={None if calib.vp is None else calib.vp.round(0)}")
    cap.set(cv2.CAP_PROP_POS_MSEC, args.start * 1000)     # rewind; live: just continues

    # count line at a fixed along-belt position
    x_line = args.line * PROC_W
    y_edge = calib.p0[1] + (x_line - calib.p0[0]) * calib.d[1] / calib.d[0]
    line_u = float(calib.u([[x_line, y_edge]])[0])
    tracker = Tracker(line_u, max_missed=int(fps * 0.5))
    belt = BeltSpeed(fps)

    writer = None
    if args.out:
        writer = cv2.VideoWriter(args.out, cv2.VideoWriter_fourcc(*"mp4v"), fps, (PROC_W, PROC_H))

    frame_i, t_proc, belt_dir, dir_votes = 0, [], 0, 0.0
    while True:
        ok, f = cap.read()
        if not ok:
            break
        t0 = time.perf_counter()
        frame = cv2.resize(f, (PROC_W, PROC_H))
        hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
        t = args.start + frame_i / fps

        # too dark to see anything (light failure): hold state, don't guess
        if float(hsv[..., 2].mean()) < 35:
            t_proc.append(time.perf_counter() - t0)
            vis = draw(frame, tracker, belt, calib, 1.0 / np.mean(t_proc[-30:]), belt.speed, dark=True)
            if writer:
                writer.write(vis)
            if args.show:
                cv2.imshow("Guardex conveyor counter", vis)
                if cv2.waitKey(1) & 0xFF == 27:
                    break
            frame_i += 1
            belt.prev_u = None
            continue

        # belt speed
        marks = calib.on_tape_line(tape_centroids(hsv))
        u_marks = calib.u(marks) if len(marks) else np.array([])
        belt_du = belt.update(u_marks)
        dir_votes = 0.95 * dir_votes + belt_du
        if abs(dir_votes) > 0.5:
            belt_dir = 1 if dir_votes > 0 else -1

        # objects
        dets, _ = detect_objects(frame, hsv, belt_colour, calib, args.min_cm2, args.max_cm2)
        us = calib.u([d["g"] for d in dets]) if dets else []
        tracker.step(dets, list(us), t, belt_du, belt_dir)

        t_proc.append(time.perf_counter() - t0)
        fps_proc = 1.0 / np.mean(t_proc[-30:])
        vis = draw(frame, tracker, belt, calib, fps_proc, belt.speed)
        if writer:
            writer.write(vis)
        if args.show:
            cv2.imshow("Guardex conveyor counter", vis)
            if cv2.waitKey(1) & 0xFF == 27:
                break
        frame_i += 1

    cap.release()
    if writer:
        writer.release()
    if args.show:
        cv2.destroyAllWindows()
    if args.csv:
        with open(args.csv, "w", newline="") as fh:
            w = csv.DictWriter(fh, fieldnames=["time_s", "object_id", "count", "object_speed_cm_s"],
                               extrasaction="ignore")
            w.writeheader()
            w.writerows(tracker.events)
    print(f"frames={frame_i}  total count={tracker.count}  "
          f"avg processing={1000 * np.mean(t_proc):.1f} ms/frame ({1 / np.mean(t_proc):.0f} FPS)")
    for e in tracker.events:
        print({k: e[k] for k in ("time_s", "object_id", "count", "object_speed_cm_s")})


if __name__ == "__main__":
    main()
