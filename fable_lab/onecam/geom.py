"""Measuring from one wrist camera's colour and depth pictures: what the recipes use between a small model's "it is
about here" and a move. Everything works from the camera's pose, the two pictures and sizes stated in task.json.

Depth gives where a surface is (a height, a plane, which patch belongs to a thing); the colour picture, sampled along
lines laid in space at that depth, gives its edges finely. A real depth camera blurs edges more than this simulation
does, so fine sideways figures are always taken from colour edges, never from the outline of a depth patch alone.
"""
from __future__ import annotations

import cv2
import numpy as np

MM = 0.001


def point_at(cam, depth, u, v, r=3, rim=False):
    """The 3-D point at a pixel: median of the depth readings within r pixels (for a hole, whose middle shows its bottom,
    the nearer readings round it: rim=True). None if fewer than 30 % of the window has a reading."""
    ui, vi = int(round(u)), int(round(v))
    win = depth[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1]
    good = win[win > 0]
    if len(good) < 0.3 * win.size:
        return None
    return cam.at_depth(u, v, float(np.percentile(good, 20) if rim else np.median(good)))


def cloud_near(cam, depth, u, v, half_px):
    """Readings in a square window round a pixel as (points N x 3 in the robot frame, pixels N x 2)."""
    h, w = depth.shape
    x0, x1, y0, y1 = max(0, int(u - half_px)), min(w, int(u + half_px)), max(0, int(v - half_px)), min(h, int(v + half_px))
    sub = depth[y0:y1, x0:x1]
    vv, uu = np.nonzero(sub > 0)
    z = sub[vv, uu]
    uu, vv = uu + x0, vv + y0
    d = np.stack([(uu + 0.5 - cam.w / 2) / cam.f, (vv + 0.5 - cam.h / 2) / cam.f, np.ones(len(uu))], axis=1) * z[:, None]
    return cam.p + d @ cam.R.T, np.stack([uu, vv], axis=1)


def level_patch(cam, depth, seed_uv, z_lo, z_hi, half_px=220):
    """The connected patch of readings round a pixel whose HEIGHT (robot z) lies between z_lo and z_hi: the top face of
    a thing of known height. Returns (points N x 3, mask of the window, window origin) or None."""
    h, w = depth.shape
    u, v = seed_uv
    x0, x1, y0, y1 = max(0, int(u - half_px)), min(w, int(u + half_px)), max(0, int(v - half_px)), min(h, int(v + half_px))
    sub = depth[y0:y1, x0:x1]
    uu, vv = np.meshgrid(np.arange(x0, x1), np.arange(y0, y1))
    d = np.stack([(uu + 0.5 - cam.w / 2) / cam.f, (vv + 0.5 - cam.h / 2) / cam.f, np.ones_like(uu, float)], axis=-1) * sub[..., None]
    X = cam.p + d @ cam.R.T
    m = ((sub > 0) & (X[..., 2] > z_lo) & (X[..., 2] < z_hi)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((3, 3), np.uint8))
    n, lab = cv2.connectedComponents(m)
    su, sv = int(round(u)) - x0, int(round(v)) - y0
    if not (0 <= su < m.shape[1] and 0 <= sv < m.shape[0]):
        return None
    l = lab[sv, su]
    if l == 0:                                          # the seed is just off the patch: take the nearest patch within 12 px
        ys, xs = np.nonzero(lab)
        if len(xs) == 0:
            return None
        i = int(np.argmin((xs - su) ** 2 + (ys - sv) ** 2))
        if (xs[i] - su) ** 2 + (ys[i] - sv) ** 2 > 144:
            return None
        l = lab[ys[i], xs[i]]
    sel = lab == l
    return X[sel], sel, (x0, y0)


def box_top(points):
    """The rectangle that best holds a level patch of points: (centre xy, long-axis direction xy (unit), long, short) in m."""
    (cx, cy), (a, b), ang = cv2.minAreaRect((points[:, :2] * 1e5).astype(np.float32))
    ang = np.radians(ang)
    ax = np.array([np.cos(ang), np.sin(ang)])
    if b > a:
        a, b, ax = b, a, np.array([-ax[1], ax[0]])
    return np.array([cx, cy]) / 1e5, ax, a / 1e5, b / 1e5


def upright_plane(points):
    """An upright plane through points (its normal is level): (unit normal xy, offset d with n . xy = d, scatter in m).
    Fitted twice, the second time without the points furthest off."""
    P = points[:, :2]
    keep = np.ones(len(P), bool)
    for _ in range(3):
        c = P[keep].mean(axis=0)
        _, _, vt = np.linalg.svd(P[keep] - c, full_matrices=False)
        n = vt[1]
        r = (P - c) @ n
        s = float(np.std(r[keep]))
        keep = np.abs(r) < max(2.5 * s, 0.0004)
    return n, float(c @ n), s, keep


def main_upright_plane(points, near_xy, near, tol=0.0005, tries=400, seed=0):
    """The upright plane holding the most of the points among those that pass within `near` of a place (two faces of a
    block in one patch): (unit normal xy, offset, scatter of its points, which points are on it) or None."""
    P = points[:, :2]
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(tries):
        i, j = rng.choice(len(P), 2, replace=False)
        t = P[j] - P[i]
        L = np.linalg.norm(t)
        if L < 0.003:
            continue
        n = np.array([-t[1], t[0]]) / L
        if abs((np.asarray(near_xy) - P[i]) @ n) > near:
            continue
        inl = np.abs((P - P[i]) @ n) < tol
        if best is None or inl.sum() > best.sum():
            best = inl
    if best is None or best.sum() < 50:
        return None
    c = P[best].mean(axis=0)
    _, _, vt = np.linalg.svd(P[best] - c, full_matrices=False)
    n = vt[1]
    r = (P - c) @ n
    keep = np.abs(r) < 2 * tol
    return n, float(c @ n), float(np.std(r[keep])), keep


def sample_line(gray, cam, X0, e, s_mm):
    """Grey levels along the 3-D line X0 + s e (s in mm), read from the colour picture."""
    P = np.array([cam.project(X0 + s * MM * e)[0] for s in s_mm], np.float32)
    return cv2.remap(gray.astype(np.float32), P[:, 0].reshape(1, -1), P[:, 1].reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def crossing(s, g, i0, i1, level):
    """Where the profile g(s) first crosses a level going from index i0 toward i1 (sub-sample), or None."""
    step = 1 if i1 >= i0 else -1
    for i in range(i0, i1, step):
        a, b = g[i] - level, g[i + step] - level
        if a == 0:
            return float(s[i])
        if a * b < 0:
            return float(s[i] + (s[i + step] - s[i]) * a / (a - b))
    return None


def bright_band(s, g, width_mm, tol_mm, centre_hint=0.0):
    """A bright band of about a known width on a darker ground, in a profile g(s): its two edges at half height.
    Returns (left, right) in the units of s, or None."""
    g = np.convolve(g, np.ones(5) / 5, mode="same")
    ds = float(s[1] - s[0])
    i_c = int(np.argmin(np.abs(s - centre_hint)))
    k = int(0.25 * width_mm / ds)
    bright = float(np.median(g[max(0, i_c - k):i_c + k + 1]))
    w = int((width_mm / 2 + 4.0) / ds)
    lo_l, lo_r = float(g[max(0, i_c - w):i_c].min()), float(g[i_c:i_c + w].min())
    if bright - max(lo_l, lo_r) < 25:
        return None
    left = crossing(s, g, i_c, max(0, i_c - w), (bright + lo_l) / 2)
    right = crossing(s, g, i_c, min(len(s) - 1, i_c + w), (bright + lo_r) / 2)
    if left is None or right is None or abs((right - left) - width_mm) > tol_mm:
        return None
    return left, right


def step_edge(s, g, lo, hi):
    """The sharpest step of the profile g(s) for s between lo and hi: where it is (sub-sample), and its size (signed)."""
    g = np.convolve(g, np.ones(7) / 7, mode="same")
    d = np.gradient(g, s)
    idx = np.where((s >= lo) & (s <= hi))[0]
    if len(idx) < 5:
        return None, 0.0
    i = int(idx[np.argmax(np.abs(d[idx]))])
    if 0 < i < len(s) - 1:                                   # parabola through the gradient's peak
        a, b, c = abs(d[i - 1]), abs(d[i]), abs(d[i + 1])
        den = a - 2 * b + c
        off = 0.5 * (a - c) / den if den != 0 else 0.0
    else:
        off = 0.0
    k = int(1.0 / (s[1] - s[0]))
    size = float(g[min(len(g) - 1, i + k)] - g[max(0, i - k)])
    return float(s[i] + off * (s[1] - s[0])), size


def opening_ends(s, g, half_mm=6.25, lip_mm=2.2):
    """A dark opening with a bright lip at each end, on a mid-grey face, in a profile along the face: the lips' OUTER ends
    (face -> bright going inward). Returns dict(left, right, centre, width, dark_left, dark_right) in the units of s, or None.
    Either outer end may be None if that lip cannot be seen (something in front of it)."""
    g7 = np.convolve(g, np.ones(7) / 7, mode="same")
    core = (s > -half_mm + 2.5) & (s < half_mm - 2.5)
    if not core.any():
        return None
    dark = float(np.median(g7[core]))
    out = {}
    for name, sgn in (("left", -1.0), ("right", 1.0)):
        zone = (s * sgn > half_mm - 2.0) & (s * sgn < half_mm + lip_mm + 1.0)       # where the dark ends and the lip is
        far = (s * sgn > half_mm + lip_mm + 1.5) & (s * sgn < half_mm + lip_mm + 4.5)
        if not zone.any() or not far.any():
            out[name], out["dark_" + name] = None, None
            continue
        peak, face = float(g7[zone].max()), float(np.median(g7[far]))
        # inner end of the lip: dark -> bright
        e_in, size_in = step_edge(s, g, sgn * (half_mm - 2.0) if sgn > 0 else sgn * (half_mm + 1.0), sgn * (half_mm + 1.0) if sgn > 0 else sgn * (half_mm - 2.0))
        out["dark_" + name] = e_in if abs(size_in) > 25 else None
        if peak - face < 18 or peak - dark < 30:
            out[name] = None
            continue
        ip = int(np.where(zone)[0][np.argmax(g7[zone])])
        level = (peak + face) / 2
        j = ip
        step = int(sgn)
        while 0 < j < len(s) - 1 and g7[j] > level and abs(s[j] - s[ip]) < lip_mm + 1.5:
            j += step
        if g7[j] > level:
            out[name] = None
            continue
        a, b = g7[j - step] - level, g7[j] - level
        out[name] = float(s[j - step] + (s[j] - s[j - step]) * a / (a - b))
    if out["left"] is not None and out["right"] is not None:
        out["centre"], out["width"] = (out["left"] + out["right"]) / 2, out["right"] - out["left"]
    return out
