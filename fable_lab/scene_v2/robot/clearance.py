"""How close do the two arms come to each other, and to the robot's own column and cross beam?

Uses only what the robot knows about itself: its joint angles and its own shape (spheres along each arm and tool,
the same model as reach_check.body_points). No object positions.
"""
from __future__ import annotations

import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fr5_kin as K  # noqa: E402
import layout2 as L  # noqa: E402
import reach_check as RC  # noqa: E402

PART = (["shoulder"] + ["shoulder"] * 2 + ["upper arm"] * 6 + ["elbow"] + ["forearm"] * 7 + ["wrist"] * 3 + ["tool body"] * 4 + ["fingers / tool tip"] * 5)


def spheres(q, side, X, Z, mount):
    """[(centre, radius, part name)] of one arm at joint angles q."""
    _, fr = K.fk(np.asarray(q, float)[None], RC.TOOL, L.arm_base(side, X, Z, mount))
    pts = RC.body_points(fr[0], hand=L.has_hand(side))
    if L.has_hand(side):
        return [(p, r, PART[i] if i < len(pts) - 3 else "hand") for i, (p, r, _) in enumerate(pts)]
    return [(p, r, PART[i]) for i, (p, r, _) in enumerate(pts)]


def arm_to_arm(qR, qL, X, Z, mount):
    """(smallest gap in metres, part of the right arm, part of the left arm). Negative = overlapping."""
    A, B = spheres(qR, 1, X, Z, mount), spheres(qL, -1, X, Z, mount)
    best = (1e9, "", "")
    for pa, ra, na in A[3:]:                    # the shoulders are fixed 0.44 m apart
        for pb, rb, nb in B[3:]:
            d = float(np.linalg.norm(pa - pb)) - ra - rb
            if d < best[0]:
                best = (d, na, nb)
    return best


def arm_to_frame(q, side, X, Z, mount):
    """Smallest gap between one arm (from the forearm outward) and the robot's own column and cross beam."""
    best = (1e9, "")
    for p, r, name in spheres(q, side, X, Z, mount)[10:]:
        cy = L.RAIL_Y - L.column_back(mount)
        column = ((X - 0.08, cy - 0.08, 0.0), (X + 0.08, cy + 0.08, Z + 0.05))
        if mount == "side":         # torso block between the shoulders
            top = ((X - L.ARM_DX, L.RAIL_Y - 0.09, Z - 0.15), (X + L.ARM_DX, L.RAIL_Y + 0.09, Z + 0.15))
        else:                       # cross beam under the arms' mounting faces
            top = ((X - L.ARM_DX - 0.10, L.RAIL_Y - 0.07, Z - 0.06), (X + L.ARM_DX + 0.10, L.RAIL_Y + 0.07, Z))
        for lo, hi in (column, top):
            c = np.clip(p, lo, hi)
            d = float(np.linalg.norm(p - c)) - r
            if d < best[0]:
                best = (d, name)
    return best
