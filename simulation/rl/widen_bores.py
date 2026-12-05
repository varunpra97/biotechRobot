r"""Clearance curriculum for the joint-space centrifuge insert: copies of rl/assets/centrifuge.usda whose rotor bores
are widened by DELTA (the vertices within WALL_R of a bore's axis, along its length, pushed out radially). The bore
axes, openings and the env's success test are unchanged; only the collider gets more clearance (real: 8 mm bore,
7 mm tube, 0.5 mm per side).

Usage (Isaac Lab venv, which has pxr):  python widen_bores.py 0.002 0.001
"""
import sys
from pathlib import Path

import numpy as np
from pxr import Usd, UsdGeom, Vt

HERE = Path(__file__).resolve().parent
SRC = HERE / "assets" / "centrifuge.usda"
B = np.load(HERE / "assets" / "centrifuge_bores.npz")
WALL_R = 0.0043               # bore wall vertices sit at 3.65-4.07 mm from the axis
S_RANGE = (-0.02, 0.025)      # along the axis (bore: -14 .. +17 mm)

stage = Usd.Stage.Open(str(SRC))
mesh = UsdGeom.Mesh(stage.GetPrimAtPath("/Centrifuge/mesh"))
PTS0 = np.array(mesh.GetPointsAttr().Get(), dtype=np.float64)       # read once: the opened stage is cached

for arg in sys.argv[1:]:
    delta = float(arg)
    out = HERE / "assets" / f"centrifuge_wide{int(round(delta * 1e4)):02d}.usda"     # e.g. _wide20 = +2.0 mm
    pts = PTS0.copy()
    moved = np.zeros(len(pts), bool)
    for p0, ax in zip(B["point"], B["axis"]):
        d = pts - p0
        s = d @ ax
        rv = d - s[:, None] * ax
        r = np.linalg.norm(rv, axis=1)
        # radial remap, continuous and monotonic: r + delta inside WALL_R, easing back to r at WALL_R + 2 delta (so
        # the hub-face vertices just outside the wall move too, and nothing ends up inside the widened bore)
        sel = (r < WALL_R + 2 * delta) & (r > 1e-6) & (s > S_RANGE[0]) & (s < S_RANGE[1])
        rn = np.where(r < WALL_R, r + delta, 0.5 * r + delta + 0.5 * WALL_R)
        pts[sel] += rv[sel] / r[sel, None] * (rn[sel] - r[sel])[:, None]
        moved |= sel
    mesh.GetPointsAttr().Set(Vt.Vec3fArray.FromNumpy(pts.astype(np.float32)))
    stage.GetRootLayer().Export(str(out))
    print(f"+{delta * 1000:.1f} mm -> {out.name}: {int(moved.sum())} of {len(pts)} vertices moved", flush=True)
