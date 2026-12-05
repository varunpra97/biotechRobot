"""The centrifuge rotor as the one-camera drivers measured it (data/onecam/tube/notes.md), for the tube recipe and for
labelling pictures: a hub on a vertical axis, 24 bores every 15 degrees leaning 45 degrees, mouths on a cone face.

Measured by Fable's drivers with the wrist camera's depth (not from the simulator): a seated tube's cap top is 56.0 mm
from the axis and 1.3 mm above the hub's top; a bore's mouth centre is 58.6 mm from the axis and 1 mm below the hub's
top. Where the axis is, how high the hub is and how the rotor is turned are measured in each episode.
"""
from __future__ import annotations

import numpy as np

import geom

MM = 0.001
N = 24
STEP = 2 * np.pi / N
CAP_R, CAP_DZ = 56.0 * MM, 1.3 * MM            # a seated cap's top: from the axis, above the hub's top
MOUTH_R, MOUTH_DZ = 58.6 * MM, -1.0 * MM       # a bore mouth's centre
HUB_R = 18.0 * MM


def hub(cam, depth, uv):
    """The rotor's axis and the hub top's height from the depth picture, given a pixel on the hub's top.
    Returns (axis xy, hub top z, points used) or None."""
    P = geom.point_at(cam, depth, *uv, r=4)
    if P is None:
        return None
    r = geom.level_patch(cam, depth, uv, P[2] - 1.2 * MM, P[2] + 1.2 * MM, half_px=160)
    if r is None or len(r[0]) < 200:
        return None
    X = r[0]
    lo, hi = np.percentile(X[:, :2], 1, axis=0), np.percentile(X[:, :2], 99, axis=0)
    if np.max(hi - lo) > 2 * HUB_R + 8 * MM or np.min(hi - lo) < HUB_R:
        return None                                    # not a patch of the hub's size
    return (lo + hi) / 2, float(np.median(X[:, 2])), int(len(X))


def unit(theta):
    return np.array([np.cos(theta), np.sin(theta), 0.0])


def bore_axis(theta):
    """Direction from a seated tube's cap to its tip: outward and down at 45 degrees."""
    return np.array([np.cos(theta), np.sin(theta), -1.0]) / np.sqrt(2.0)


def cap_top(A, z_hub, theta):
    return np.array([A[0], A[1], z_hub + CAP_DZ]) + unit(theta) * CAP_R


def mouth(A, z_hub, theta):
    return np.array([A[0], A[1], z_hub + MOUTH_DZ]) + unit(theta) * MOUTH_R


def angle_of(A, X):
    return float(np.arctan2(X[1] - A[1], X[0] - A[0]))


def phase_from(A, X):
    """The places' angles are phase + 15 n degrees; the phase that puts a place at point X."""
    return float(np.mod(angle_of(A, X), STEP))


def occupied(cam, depth, A, z_hub, theta):
    """Is a capped tube sitting in the place at theta? True / False, or None if the depth picture cannot tell
    (out of the picture, no reading, or something else in the way)."""
    C = cap_top(A, z_hub, theta)
    px, zc = cam.project(C)
    if zc <= 0.03 or not (6 <= px[0] < cam.w - 6 and 6 <= px[1] < cam.h - 6):
        return None
    ui, vi = int(round(px[0])), int(round(px[1]))
    win = depth[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
    good = win[win > 0]
    if len(good) < 0.4 * win.size:
        return None
    z = float(np.median(good))
    if abs(z - zc) < 2.2 * MM:
        return True
    if z > zc + 3.0 * MM:
        return False
    return None


def places(cam, depth, A, z_hub, phase):
    """Every place: list of dict(n, theta, occupied (True / False / None), mouth pixel or None if outside the picture)."""
    out = []
    for n in range(N):
        th = phase + n * STEP
        px, zc = cam.project(mouth(A, z_hub, th))
        inside = zc > 0.03 and 8 <= px[0] < cam.w - 8 and 8 <= px[1] < cam.h - 8
        out.append({"n": n, "theta": float(th), "occupied": occupied(cam, depth, A, z_hub, th), "mouth_px": [float(px[0]), float(px[1])] if inside else None, "depth": float(zc)})
    return out


def mouth_in_view(cam, depth, A, z_hub, theta):
    """Is the mouth of the place at theta seen in this picture (inside it, with nothing nearer in front)? True / False / None."""
    M = mouth(A, z_hub, theta)
    px, zc = cam.project(M)
    if zc <= 0.03 or not (8 <= px[0] < cam.w - 8 and 8 <= px[1] < cam.h - 8):
        return False
    ui, vi = int(round(px[0])), int(round(px[1]))
    win = depth[max(0, vi - 6):vi + 7, max(0, ui - 6):ui + 7]
    good = win[win > 0]
    if len(good) < 0.3 * win.size:
        return None
    return bool(np.percentile(good, 20) > zc - 4.0 * MM)


def ring_profile(cam, depth, A, z_hub, step_deg=0.25):
    """Round the ring of bore mouths: how far the surface the camera sees lies beyond (+) or before (-) the cone face,
    along the viewing ray, in mm; nan where the ring is outside the picture or has no reading. (angles in degrees, values)"""
    phis = np.arange(0.0, 360.0, step_deg)
    out = np.full(len(phis), np.nan)
    for i, ph in enumerate(np.radians(phis)):
        X = mouth(A, z_hub, ph)
        px, zc = cam.project(X)
        if zc <= 0.03 or not (2 <= px[0] < cam.w - 2 and 2 <= px[1] < cam.h - 2):
            continue
        z = float(depth[int(round(px[1])), int(round(px[0]))])
        if z > 0:
            out[i] = (z - zc) * float(np.linalg.norm(cam.ray(px[0], px[1]))) / MM
    return phis, out


def phase_by_depth(cam, depth, A, z_hub):
    """How the rotor is turned, from the depth picture alone: the places are at phase + 15 n degrees. Round the ring a mouth
    shows as a hole and a seated cap as a bump, with plain cone face between them; the phase is the turn of a 15-degree
    comb that puts the most hole-or-bump on its teeth and the least between. Returns (phase in radians, contrast in mm,
    places in view) or None."""
    phis, b = ring_profile(cam, depth, A, z_hub)
    a = np.minimum(np.abs(b), 4.0)
    step = phis[1] - phis[0]
    per = int(round(15.0 / step))
    ok = ~np.isnan(a)
    if ok.sum() < 8 * per:
        return None
    fold_sum = np.zeros(per)
    fold_n = np.zeros(per)
    idx = np.arange(len(phis)) % per
    np.add.at(fold_sum, idx[ok], a[ok])
    np.add.at(fold_n, idx[ok], 1)
    f = fold_sum / np.maximum(fold_n, 1)                               # the mean profile over one 15-degree pitch
    w = int(round(2.0 / step))
    k = np.arange(-w, w + 1)
    score = np.array([f[(i + k) % per].mean() - f[(i + per // 2 + k) % per].mean() for i in range(per)])
    i0 = int(np.argmax(score))
    if score[i0] < 0.6:
        return None
    # refine: the middle of the tooth = the centroid of the profile round the best turn
    j = np.arange(-per // 3, per // 3 + 1)
    v = f[(i0 + j) % per] - np.min(f)
    off = float((v * j).sum() / max(v.sum(), 1e-9))
    return float(np.radians(((i0 + off) * step) % 15.0)), float(score[i0]), int(ok.sum() // per)
