"""Where should the two-arm robot stand, and how should the arms be mounted?

For each way of mounting the arms and each (rail position X, lift height Z), count the targets that BOTH arms can
reach without touching the bench, the centrifuge, its open lid, the rotor, the rack or the column: one arm with the
tube gripper (fingers across the bore, in the radial plane), the other with the lid tool (suction cup on the lid).
Arms are tested with every tool, since the tools are swapped.

Checks are geometric (joint limits + spheres along the links against simple obstacle shapes). No dynamics, no path
between poses, and the two arms are not checked against each other.

Usage (any Python with numpy):
    python fable_lab/scene_v2/robot/reach_check.py centrifuge [--mounts upright,tilt45,front,side]
    python fable_lab/scene_v2/robot/reach_check.py rack --mount front
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent))
import fr5_kin as K  # noqa: E402
import layout2 as L  # noqa: E402
from layout2 import P  # noqa: E402

MM = 0.001
COLUMN_BACK = L.column_back(L.DEFAULT_MOUNT)       # set by the caller if another mounting is used
TOOL = np.eye(4)
TOOL[2, 3] = L.TOOL_LEN
BOWL_AXIS = L.ROTOR_ORIGIN[:2]
CH_FLOOR = L.DECK_Z - P.CF_BOWL_DEPTH * MM
CF_X = (L.CF_ORIGIN[0], L.CF_ORIGIN[0] + P.CF_W * MM)
CF_Y = (L.CF_ORIGIN[1], L.CF_ORIGIN[1] + P.CF_D * MM)
HINGE_Y = L.CF_ORIGIN[1] + P.CF_HINGE_Y * MM
RACK_HALF = ((P.RACK_N - 1) * P.RACK_PITCH + P.RACK_HOLE_D + 2 * P.RACK_MARGIN) / 2 * MM
RACK_TOP = L.BENCH_TOP + (P.RACK_HEIGHT + P.RACK_TUBE_ABOVE + P.LID_PLATE_H) * MM


def frame(z, y, p):
    z = np.asarray(z, float) / np.linalg.norm(z)
    y = np.asarray(y, float)
    y = y - (y @ z) * z
    y /= np.linalg.norm(y)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(y, z), y, z, p
    return T


def body_points(frames, hand=None):
    """Spheres along one arm pose: [(point, radius, is_finger)]. frames: (7,4,4) from fr5_kin.fk."""
    def at(i, x, y, z):
        return frames[i, :3, :3] @ np.array([x, y, z]) + frames[i, :3, 3]

    pts = [(at(0, 0, 0, 0.15), 0.075, False)]
    pts += [(at(1, 0, 0, z), 0.065, False) for z in (0.04, 0.13)]
    pts += [(at(1, x, 0, 0.13), 0.062, False) for x in np.linspace(-0.07, -0.425, 6)]
    pts += [(at(1, -0.425, 0, z), 0.062, False) for z in (0.07,)]
    pts += [(at(2, x, 0, 0.008), 0.055, False) for x in np.linspace(0.0, -0.395, 7)]
    pts += [(at(3, 0, 0, 0.10), 0.047, False), (at(4, 0, 0, 0.10), 0.047, False), (at(5, 0, 0, 0.075), 0.045, False)]
    if hand is None:
        hand = len(L.HAND_ARMS) == 2
    if hand and L.HAND_MODEL == "xela":            # the LeapXELA hand: palm (two spheres), then the fingers' working space below it
        return pts + [(at(6, -0.070, 0.038, 0.090), 0.090, False), (at(6, 0.0, 0.038, 0.095), 0.085, False),
                      (at(6, 0.0, 0.030, 0.150), 0.045, True)]        # ends 22 mm short of the pinch point, like the plain hand's
    if hand:                                       # palm (two spheres), then the fingers' working space in front of it
        return pts + [(at(6, -0.03, 0.045, 0.07), 0.085, False), (at(6, 0.07, 0.045, 0.08), 0.075, False),
                      (at(6, 0.02, 0.02, 0.15), 0.045, True)]
    pts += [(at(6, 0, 0, z), L.TOOL_BODY_R, False) for z in np.linspace(0.02, L.TOOL_BODY_LEN - 0.02, 4)]
    pts += [(at(6, 0, 0, z), L.FINGER_R, True) for z in np.linspace(L.TOOL_BODY_LEN + 0.01, L.TOOL_LEN - 0.012, 5)]
    return pts


def hits(p, r, finger, X, Z):
    """Does a sphere touch an obstacle?"""
    x, y, z = p
    if y + r > 0.0 and z - r < L.BENCH_TOP:                                   # bench (top and front)
        return "bench"
    if z - r < 0.05:
        return "floor"
    in_cf_x = CF_X[0] - r < x < CF_X[1] + r
    d = math.hypot(x - BOWL_AXIS[0], y - BOWL_AXIS[1])
    if in_cf_x and CF_Y[0] - r < y < CF_Y[1] + r and z - r < L.DECK_Z:        # housing, except inside the chamber
        if not (d + r < P.CF_BOWL_D / 2 * MM and z - r > CH_FLOOR):
            return "housing"
    if in_cf_x and y + r > HINGE_Y - 0.03 and z - r < L.BENCH_TOP + P.CF_OPEN_H * MM and y - r < HINGE_Y + 0.06:
        return "lid"
    if in_cf_x and y + r > HINGE_Y and z - r < L.BENCH_TOP + P.CF_H * MM:
        return "rear"
    if not finger and d - r < P.ROTOR_OD / 2 * MM:                            # rotor (the fingers work at its face)
        top = L.ROTOR_ORIGIN[2] - min(0.024, max(0.0, 0.0699 - (d - r)))
        if z - r < top:
            return "rotor"
    if not finger and abs(x - L.RACK_ORIGIN[0]) < RACK_HALF + r and abs(y - L.RACK_ORIGIN[1]) < RACK_HALF + r and z - r < RACK_TOP:
        return "rack"
    if abs(x - X) < 0.08 + r and L.RAIL_Y - COLUMN_BACK - 0.08 - r < y < L.RAIL_Y - COLUMN_BACK + 0.08 + r and z - r < Z + 0.05:
        return "column"
    return None


def clear(frames, X, Z, skip=2):
    for p, r, finger in body_points(frames)[skip:]:      # the first spheres sit at the mount itself
        h = hits(p, r, finger, X, Z)
        if h:
            return h
    return None


def reachable(T_des, base, X, Z, rng, seeds=None):
    """A collision-free joint solution for the pose, or None (and why)."""
    sols = K.ik(T_des, TOOL, base, seeds=seeds, n_seeds=32, iters=90, rng=rng)
    if len(sols) == 0:
        return None, "no joint solution"
    why = None
    _, frames = K.fk(sols, TOOL, base)
    for q, fr in zip(sols, frames):
        why = clear(fr, X, Z)
        if why is None:
            return q, None
    return None, why


def targets(kind, step):
    """{name: {"grip": [pose alternatives], "lid": [pose alternatives]}}; each alternative is a list of poses that
    must all be reachable (approach pose, then working pose)."""
    out = {}
    if kind == "centrifuge":
        for i in range(0, P.ROTOR_N, step):
            e, ax, xr = L.rotor_bore(i)
            grip = [[frame(-ax, sgn * xr, e + (0.004 + back) * ax) for back in (0.06, 0.0)] for sgn in (1.0, -1.0)]
            t = np.cross(ax, xr)
            lid_top = e + (P.TUBE_RIM_H + P.LID_PLATE_H) * MM * ax
            lid = [[frame(-ax, math.cos(a) * xr + math.sin(a) * t, lid_top + back * ax) for back in (0.06, 0.0)]
                   for a in np.radians([0, 90, 180, 270])]
            out[f"bore {i}"] = {"grip": grip, "lid": lid}
    else:
        n = P.RACK_N - 1
        for r, c in [(0, 0), (0, n), (n, 0), (n, n), (n // 2, n // 2), (0, n // 2), (n, n // 2), (n // 2, 0), (n // 2, n)][::step]:
            s = L.rack_slot(r, c)
            dirs = [np.array([math.cos(a), math.sin(a), 0.0]) for a in np.radians([45, 135, 225, 315])]
            grip = [[frame((0, 0, -1), y, s + (0, 0, h)) for h in (0.09, 0.020)] for y in dirs]     # body, tube lifted 25 mm
            lid = [[frame((0, 0, -1), y, s + (0, 0, P.LID_PLATE_H * MM + h)) for h in (0.06, 0.0)] for y in dirs]
            out[f"rack {r},{c}"] = {"grip": grip, "lid": lid}
        s = L.STAND_ORIGIN + np.array([0, 0, 0.055])
        out["stand"] = {"grip": [[frame((0, 0, -1), (1, 0, 0), s + (0, 0, h)) for h in (0.06, 0.0)]],
                        "lid": [[frame((0, 0, -1), (1, 0, 0), s + (0, 0, h)) for h in (0.06, 0.0)]]}
    return out


def evaluate(mount, X, Z, tg, rng):
    """{target: {"L": {"grip": bool, "lid": bool}, "R": {...}, "why": ...}}"""
    res = {}
    for name, alts in tg.items():
        row = {"why": {}}
        for side, tag in ((-1, "L"), (1, "R")):
            base = L.arm_base(side, X, Z, mount)
            row[tag] = {}
            for tool in ("grip", "lid"):
                ok, why = False, None
                for poses in alts[tool]:
                    q, why = None, None
                    for T in poses:
                        q, why = reachable(T, base, X, Z, rng, seeds=None)
                        if q is None:
                            break
                    if q is not None:
                        ok = True
                        break
                row[tag][tool] = ok
                if not ok:
                    row["why"][f"{tag} {tool}"] = why
        res[name] = row
    return res


def both(row):
    return (row["L"]["grip"] and row["R"]["lid"]) or (row["R"]["grip"] and row["L"]["lid"])


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=["centrifuge", "rack"])
    ap.add_argument("--mounts", default="upright,tilt45,front,side")
    ap.add_argument("--xs", default=None, help="rail positions, comma separated")
    ap.add_argument("--zs", default="1.0,1.15,1.3,1.45,1.6")
    ap.add_argument("--step", type=int, default=2, help="use every step-th target")
    ap.add_argument("--out", default=None)
    args = ap.parse_args()
    xs = [float(v) for v in (args.xs or ("-0.95,-0.75,-0.55,-0.35,-0.15" if args.kind == "centrifuge" else "-0.5,-0.3,-0.1,0.1")).split(",")]
    zs = [float(v) for v in args.zs.split(",")]
    tg = targets(args.kind, args.step)
    rng = np.random.default_rng(0)
    rows = []
    for mount in args.mounts.split(","):
        for X in xs:
            for Z in zs:
                t0 = time.time()
                res = evaluate(mount, X, Z, tg, rng)
                n_both = sum(both(r) for r in res.values())
                n_grip = sum(r["L"]["grip"] or r["R"]["grip"] for r in res.values())
                n_lid = sum(r["L"]["lid"] or r["R"]["lid"] for r in res.values())
                why = {}
                for r in res.values():
                    for k, v in r["why"].items():
                        why[v] = why.get(v, 0) + 1
                rows.append({"mount": mount, "X": X, "Z": Z, "targets": len(tg), "both": n_both, "grip_any": n_grip, "lid_any": n_lid,
                             "misses": why, "detail": {k: {"L": v["L"], "R": v["R"]} for k, v in res.items()}})
                print(f"{mount:8s} X {X:+.2f} Z {Z:.2f}: both arms {n_both:2d}/{len(tg)}  gripper {n_grip:2d}  lid tool {n_lid:2d}  "
                      f"misses {why}  ({time.time() - t0:.0f} s)", flush=True)
    rows.sort(key=lambda r: (-r["both"], -r["grip_any"] - r["lid_any"]))
    print("BEST", json.dumps([{k: r[k] for k in ("mount", "X", "Z", "both", "grip_any", "lid_any", "targets")} for r in rows[:8]]))
    if args.out:
        Path(args.out).write_text(json.dumps(rows, indent=1))


if __name__ == "__main__":
    main()
