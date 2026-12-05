"""Measurements from one picture, started from a coarse point (the small model's, or the teacher's).

The small model says WHICH thing is where, to a few pixels. These routines then measure it against the stated
dimensions (task.json) with the camera pose of the picture:
  box_fit        pose (x, y, yaw) of a box of known size standing on the desk, from its outline in the picture
  lips_centre    the socket opening's sideways centre on the block's face, from the bright rim's outer edges
  shell_in_hand  where the held plug's metal shell sits in the gripper (sideways offset, turn, tip)
Each returns its own quality figures (outline misfit in pixels, sizes in mm) so the recipe can tell when a
measurement cannot be trusted and should go to the teacher. None of them knows the true positions.
"""
from __future__ import annotations

import cv2
import numpy as np
from scipy.optimize import least_squares

MM = 0.001


# ---------------------------------------------------------------------------------------------- box from its outline
def box_corners(x, y, yaw, dims, z0):
    """The 8 corners of a box (length along its own x, width, height) standing on height z0."""
    L, W, H = dims
    c, s = np.cos(yaw), np.sin(yaw)
    out = []
    for dz in (0.0, H):
        for dx, dy in ((L / 2, W / 2), (L / 2, -W / 2), (-L / 2, -W / 2), (-L / 2, W / 2)):
            out.append([x + c * dx - s * dy, y + s * dx + c * dy, z0 + dz])
    return np.array(out)


def _hull(cam, corners):
    px = np.array([cam.project(c)[0] for c in corners], float)
    return px[cv2.convexHull(px.astype(np.float32), returnPoints=False).ravel()]


def _dist_to_poly(P, poly):
    """Distance from each point of P (N, 2) to the outline of a closed polygon (M, 2)."""
    a, b = poly, np.roll(poly, -1, axis=0)
    ab = b - a
    t = np.clip(((P[:, None, :] - a[None]) * ab[None]).sum(-1) / np.maximum((ab * ab).sum(-1), 1e-12)[None], 0, 1)
    d = np.linalg.norm(P[:, None, :] - (a[None] + t[..., None] * ab[None]), axis=-1)
    return d.min(axis=1)


def outline(gray, seed_uv, half=260, up=4, dark=True, level=None, above_obj=None):
    """The outline of the dark (or bright) patch at/nearest the seed pixel, to about a quarter pixel. Returns (points N x 2, level used)."""
    h, w = gray.shape
    u0, v0 = int(round(seed_uv[0])), int(round(seed_uv[1]))
    x0, y0, x1, y1 = max(0, u0 - half), max(0, v0 - half), min(w, u0 + half), min(h, v0 + half)
    roi = gray[y0:y1, x0:x1].astype(np.float32)
    if level is None:
        yy, xx = np.clip(v0 - y0, 0, roi.shape[0] - 1), np.clip(u0 - x0, 0, roi.shape[1] - 1)
        obj = float(np.median(roi[max(0, yy - 4):yy + 5, max(0, xx - 4):xx + 5]))
        desk = float(np.percentile(roi, 85))
        level = (obj + desk) / 2 if above_obj is None else obj + above_obj
    big = cv2.resize(roi, None, fx=up, fy=up, interpolation=cv2.INTER_LINEAR)
    m = ((big < level) if dark else (big > level)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2 * up + 1, 2 * up + 1)))
    cs, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_NONE)
    if not cs:
        return None, level
    sp = (float((seed_uv[0] - x0) * up), float((seed_uv[1] - y0) * up))
    best = max(cs, key=lambda c: (cv2.pointPolygonTest(c, sp, True), cv2.contourArea(c)))
    pts = best.reshape(-1, 2).astype(float)[::up]
    return (pts + 0.5) / up - 0.5 + np.array([x0, y0]), level


def box_fit(gray, cam, seed_uv, dims_mm, z0, half=260, level=None, yaw_hint=None, above_obj=None):
    """Fit a standing box of known size to the dark patch at the seed. Returns dict(x, y, yaw, rms_px, inliers, n) or None."""
    pts, level = outline(gray, seed_uv, half=half, level=level, above_obj=above_obj)
    if pts is None or len(pts) < 40:
        return None
    # leave out outline points on the picture's border (the patch is cut off there)
    h, w = gray.shape
    keep = (pts[:, 0] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] > 2) & (pts[:, 1] < h - 3)
    cut = int((~keep).sum())
    pts = pts[keep]
    dims = np.array(dims_mm, float) * MM
    xy0 = cam.on_plane_z(seed_uv[0], seed_uv[1], z0 + dims[2])[:2]

    def res(p):
        return _dist_to_poly(pts, _hull(cam, box_corners(p[0], p[1], p[2], dims, z0)))

    best = None
    yaws = np.radians(np.arange(0, 180, 15)) if yaw_hint is None else [yaw_hint]
    for yaw in yaws:
        r = least_squares(res, [xy0[0], xy0[1], yaw], loss="soft_l1", f_scale=1.5, x_scale=[0.005, 0.005, 0.1], diff_step=[1e-3, 1e-3, 1e-3], max_nfev=80)
        d = res(r.x)
        score = float(np.median(d))
        if best is None or score < best[0]:
            best = (score, r.x, d)
    _, p, d = best
    inl = d < 2.0
    r = least_squares(lambda q: res(q)[inl], p, x_scale=[0.005, 0.005, 0.1], diff_step=[1e-4, 1e-4, 1e-4], max_nfev=80) if inl.sum() > 30 else None
    if r is not None:
        p, d = r.x, res(r.x)
    return {"x": float(p[0]), "y": float(p[1]), "yaw": float((p[2] + np.pi) % (2 * np.pi) - np.pi), "rms_px": float(np.sqrt(np.mean(d[d < 2.0] ** 2))) if (d < 2.0).any() else 99.0,
            "inliers": float((d < 1.5).mean()), "n": int(len(pts)), "cut_off": cut, "level": float(level)}


def plug_fit(gray, cam, seed_uv, z0, grip_mm=(25.0, 16.0, 8.0), relief_mm=(8.0, 6.0, 6.0), half=140, above_obj=30, yaw_hint=None):
    """Pose (x, y of the grip's middle; yaw = the direction its TIP points) of the plug lying on the desk, from the outline of its
    black part: the moulded grip and, behind it, the narrower strain relief. The relief tells the tip end from the cable end.
    Returns dict(x, y, yaw, rms_px, inliers, flip_ratio, n) or None. flip_ratio: how much worse the same fit is turned end for end."""
    pts, level = outline(gray, seed_uv, half=half, above_obj=above_obj)
    if pts is None or len(pts) < 40:
        return None
    h, w = gray.shape
    keep = (pts[:, 0] > 2) & (pts[:, 0] < w - 3) & (pts[:, 1] > 2) & (pts[:, 1] < h - 3)
    cut = int((~keep).sum())
    pts = pts[keep]
    gd, rd = np.array(grip_mm, float) * MM, np.array(relief_mm, float) * MM
    xy0 = cam.on_plane_z(seed_uv[0], seed_uv[1], z0 + gd[2])[:2]

    def res(p):
        c, s_ = np.cos(p[2]), np.sin(p[2])
        back = (gd[0] + rd[0]) / 2
        d1 = _dist_to_poly(pts, _hull(cam, box_corners(p[0], p[1], p[2], gd, z0)))
        d2 = _dist_to_poly(pts, _hull(cam, box_corners(p[0] - c * back, p[1] - s_ * back, p[2], rd, z0 + (gd[2] - rd[2]) / 2)))
        return np.minimum(d1, d2)

    fits = []
    for yaw in (np.radians(np.arange(0, 360, 30)) if yaw_hint is None else [yaw_hint - 0.3, yaw_hint, yaw_hint + 0.3]):
        r = least_squares(res, [xy0[0], xy0[1], yaw], loss="soft_l1", f_scale=1.5, x_scale=[0.005, 0.005, 0.1], diff_step=[1e-3, 1e-3, 1e-3], max_nfev=80)
        d = res(r.x)
        fits.append((float(np.mean(np.minimum(d, 4.0))), r.x, d))
    fits.sort(key=lambda t: t[0])
    score, p, d = fits[0]
    inl = d < 2.0
    if inl.sum() > 30:
        r = least_squares(lambda q: res(q)[inl], p, x_scale=[0.005, 0.005, 0.1], diff_step=[1e-4, 1e-4, 1e-4], max_nfev=80)
        p, d = r.x, res(r.x)
    flipped = [f[0] for f in fits if np.cos(f[1][2] - p[2]) < -0.7]
    return {"x": float(p[0]), "y": float(p[1]), "yaw": float((p[2] + np.pi) % (2 * np.pi) - np.pi), "rms_px": float(np.sqrt(np.mean(d[d < 2.0] ** 2))) if (d < 2.0).any() else 99.0,
            "inliers": float((d < 1.5).mean()), "flip_ratio": float(min(flipped) / max(score, 1e-6)) if flipped else 9.0, "n": int(len(pts)), "cut_off": cut}


# ------------------------------------------------------------------------------------------------- profiles in 3-D
def sample_line(gray, cam, X0, e, s_mm):
    """Grey levels along the 3-D line X0 + s e (s in mm), read from the picture."""
    P = np.array([cam.project(X0 + s * MM * e)[0] for s in s_mm], np.float32)
    return cv2.remap(gray.astype(np.float32), P[:, 0].reshape(1, -1), P[:, 1].reshape(1, -1), cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE)[0]


def _crossing(s, g, i0, i1, level):
    """Where g crosses `level` between indices i0 and i1 (walking from i0 towards i1): first crossing, linearly interpolated."""
    step = 1 if i1 > i0 else -1
    for i in range(i0, i1, step):
        a, b = g[i] - level, g[i + step] - level
        if a == 0:
            return float(s[i])
        if a * b < 0:
            return float(s[i] + (s[i + step] - s[i]) * a / (a - b))
    return None


def lips_centre(gray, cam, face_point, normal, z, half_mm=13.0):
    """Sideways position of the opening's middle along the face (mm from face_point along e = z x normal), from the outer edges
    of the bright rim on the line at height z. Returns dict(centre_mm, width_mm, left, right, contrast) or None."""
    n = np.asarray(normal, float)
    e = np.cross([0, 0, 1.0], n)
    X0 = np.array([face_point[0], face_point[1], z])
    s = np.arange(-half_mm, half_mm + 1e-9, 0.02)
    g = np.convolve(sample_line(gray, cam, X0, e, s), np.ones(5) / 5, mode="same")
    face = float(np.median(np.r_[g[:150], g[-150:]]))                       # the block's face, at both ends of the line
    core = g[len(g) // 2 - 150:len(g) // 2 + 150]
    if face - core.min() < 25:
        return None
    dark = g < (core.min() + face) / 2                                       # the opening itself
    idx = np.where(dark)[0]
    runs = [r for r in np.split(idx, np.where(np.diff(idx) > 10)[0] + 1) if len(r) > 100]
    if not runs:
        return None
    run = min(runs, key=lambda r: abs((r[0] + r[-1]) / 2 - len(g) / 2))
    i_l, i_r = int(run[0]), int(run[-1])
    win = int(2.5 / 0.02)
    if i_l < win + 20 or i_r > len(s) - win - 20:
        return None
    pk_l, pk_r = int(np.argmax(g[i_l - win:i_l]) + i_l - win), int(np.argmax(g[i_r + 1:i_r + 1 + win]) + i_r + 1)
    if g[pk_l] - face < 20 or g[pk_r] - face < 20:
        return None
    left = _crossing(s, g, pk_l, max(0, pk_l - win), (g[pk_l] + face) / 2)
    right = _crossing(s, g, pk_r, min(len(s) - 1, pk_r + win), (g[pk_r] + face) / 2)
    if left is None or right is None:
        return None
    return {"centre_mm": (left + right) / 2, "width_mm": right - left, "left": left, "right": right,
            "contrast": float(min(g[pk_l], g[pk_r]) - face)}


def shell_in_hand(gray, cam, tool_point, R_tool, top_mm=0.25, x_from=-10.0, x_to=-23.0):
    """Where the held plug's metal shell sits in the gripper, from the wrist picture. The shell's top face is top_mm above the
    tool point (towards the wrist). Looks across the closing direction (tool y) at stations along tool x for the pattern
    dark - bright (the shell, about 12 mm) - dark, and fits a straight line through the shell's middle.
    Returns dict(y_at_0_mm, slope, yaw_deg, width_mm, n, stations) or None. y(x) = y_at_0 + slope * x, in tool axes, mm."""
    tp, R = np.asarray(tool_point, float), np.asarray(R_tool, float)
    s = np.arange(-11.0, 11.0 + 1e-9, 0.02)
    xs, mids, widths = [], [], []
    for x in np.arange(x_from, x_to - 1e-9, -0.25):
        X0 = tp + R @ np.array([x * MM, 0.0, -top_mm * MM])
        if not (20 < cam.project(X0)[0][1] < cam.h - 20):
            continue
        g = np.convolve(sample_line(gray, cam, X0, R[:, 1], s), np.ones(5) / 5, mode="same")
        bright = float(np.median(g[len(g) // 2 - 150:len(g) // 2 + 150]))          # the shell, 3 mm either side of the tool axis
        if bright < 100:
            continue
        il = np.where(g[:len(g) // 2] < bright - 60)[0]
        ir = np.where(g[len(g) // 2:] < bright - 60)[0]
        if len(il) == 0 or len(ir) == 0:
            continue
        i_l, i_r = int(il[-1]), int(ir[0] + len(g) // 2)                           # nearest dark sample on each side
        dl, dr = float(g[max(0, i_l - 15):i_l + 1].min()), float(g[i_r:i_r + 16].min())
        left = _crossing(s, g, i_l, min(len(g) - 1, i_l + 60), (bright + dl) / 2)
        right = _crossing(s, g, i_r, max(0, i_r - 60), (bright + dr) / 2)
        if left is None or right is None or not (10.5 < right - left < 13.5):
            continue
        xs.append(x), mids.append((left + right) / 2), widths.append(right - left)
    if len(xs) < 6:
        return None
    xs, mids = np.array(xs), np.array(mids)
    A = np.stack([np.ones_like(xs), xs], axis=1)
    coef, *_ = np.linalg.lstsq(A, mids, rcond=None)
    resid = mids - A @ coef
    keep = np.abs(resid) < max(0.08, 2.5 * np.std(resid))
    if keep.sum() >= 6 and keep.sum() < len(xs):
        coef, *_ = np.linalg.lstsq(A[keep], mids[keep], rcond=None)
        resid = mids[keep] - A[keep] @ coef
    # The camera is not over the tool's axis: it sees the shell's side wall on its own side, which widens the bright run that way.
    wide = float(np.median(widths)) - 12.0
    cam_y = float((cam.p - tp) @ R[:, 1])
    if 0.0 < wide < 0.4:
        coef[0] -= np.sign(cam_y) * wide / 2
    return {"y_at_0_mm": float(coef[0]), "slope": float(coef[1]), "yaw_deg": float(np.degrees(np.arctan(coef[1]))), "width_mm": float(np.median(widths)),
            "n": int(len(xs)), "x_range_mm": [float(xs.max()), float(xs.min())], "resid_mm": float(np.std(resid))}
