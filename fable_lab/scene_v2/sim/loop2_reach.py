"""A helper for the model in the loop: can an arm follow a tool path, and from which rail position?

It knows only the robot: its kinematics, joint limits, its own shape, the floor and the bench top. It knows nothing
about any object. The path's points are whatever the model worked out from the pictures.

    python loop2_reach.py <episode dir> <arm R|L> <point tool|hook|nozzle|tip> '<json: [[x,y,z], ...]>'
                          [--rot '<json 3x3, tool axes as columns>'] [--rail x1,x2,...] [--lift z]

For each rail position it reports how many arm postures can start at the first point (with the given orientation, or
the tool's present one) and follow straight lines through all the points, and for the best one: the start joint
angles (usable with {"arm": .., "q": [...]}), the least room on any joint along the way, and the smallest gap to the
other arm (which is assumed to stay where it is now).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "robot"))
sys.path.insert(0, str(HERE.parent))
import clearance as CL  # noqa: E402
import fr5_kin as K  # noqa: E402
import layout2 as L  # noqa: E402
import reach_check as RC  # noqa: E402

POINTS = {"tool": RC.TOOL}
for _n, _p in (("hook", L.HOOK_POINT), ("socket", L.CAP_POINT)):
    POINTS[_n] = np.eye(4)
    POINTS[_n][:3, 3] = _p


def own_way(frames, arm=None):
    for pt, r, _ in RC.body_points(frames, hand=L.has_hand(arm) if arm else None)[2:]:
        if pt[2] - r < 0.05:
            return "floor"
        if pt[1] + r > 0.0 and pt[2] - r < L.BENCH_TOP:
            return "bench"
    return None


def follow(base, tool, q, T0, pts, step=0.003):
    """Joint angles at each point when the path is followed by neighbouring solutions, or None."""
    rng = np.random.default_rng(0)
    out, T = [q], T0.copy()
    for p1 in pts:
        d = np.asarray(p1, float) - T[:3, 3]
        n = max(1, int(np.linalg.norm(d) / step))
        for k in range(1, n + 1):
            Tk = T.copy()
            Tk[:3, 3] = T[:3, 3] + d * k / n
            seeds = np.clip(q + rng.normal(0, 0.05, size=(8, 6)) * np.linspace(0, 1, 8)[:, None], K.LO, K.HI)
            s = K.ik(Tk, tool, base, seeds=seeds, iters=50)
            if len(s) == 0:
                return None
            s = s[np.argmin(np.abs(s - q).max(axis=1))]
            if np.abs(s - q).max() > 0.35:
                return None
            q = s
        T = T.copy()
        T[:3, 3] = p1
        out.append(q)
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("dir")
    ap.add_argument("arm", choices=["R", "L"])
    ap.add_argument("point", choices=list(POINTS))
    ap.add_argument("path")
    ap.add_argument("--rot", default=None)
    ap.add_argument("--rail", default=None)
    ap.add_argument("--lift", type=float, default=None)
    a = ap.parse_args()
    D = Path(a.dir)
    k = max(int(p.stem.split("_")[1]) for p in D.glob("out_*.json"))
    st = json.loads((D / f"out_{k:04d}.json").read_text())["state"]
    pts = [np.array(p, float) for p in json.loads(a.path)]
    R = np.array(json.loads(a.rot), float) if a.rot else np.array(st["arms"][a.arm]["tool_axes_columns"])
    Z = a.lift if a.lift is not None else st["lift_z"]
    rails = [float(x) for x in a.rail.split(",")] if a.rail else [st["rail_x"]]
    other = "L" if a.arm == "R" else "R"
    q_other = np.array(st["arms"][other]["joints"])
    side = 1 if a.arm == "R" else -1
    tool = POINTS[a.point]
    T0 = np.eye(4)
    T0[:3, :3], T0[:3, 3] = R, pts[0]
    rows = []
    for X in rails:
        X = float(np.clip(X, *L.RAIL_X))
        base = L.arm_base(side, X, Z, L.DEFAULT_MOUNT)
        best, n_ok = None, 0
        for s in K.ik(T0, tool, base, n_seeds=128, iters=120, rng=np.random.default_rng(1)):
            if own_way(K.fk(s[None], RC.TOOL, base)[1][0], a.arm):
                continue
            qs = follow(base, tool, s, T0, pts[1:])
            if qs is None:
                continue
            n_ok += 1
            room = min(float(np.degrees(np.minimum(q - K.LO, K.HI - q).min())) for q in qs)
            pair = (lambda q: (q, q_other)) if a.arm == "R" else (lambda q: (q_other, q))
            gap = min(CL.arm_to_arm(*pair(q), X, Z, L.DEFAULT_MOUNT)[0] for q in qs)
            if best is None or min(gap, 0.1) + 0.001 * room > min(best["gap_m"], 0.1) + 0.001 * best["room_deg"]:
                best = {"gap_m": gap, "room_deg": room, "q": [round(float(v), 4) for v in s]}
        row = {"rail": round(X, 3), "postures_that_can_follow_the_path": n_ok}
        if best:
            row.update({"start_joints_q": best["q"], "least_joint_room_deg": round(best["room_deg"], 1),
                        "smallest_gap_to_other_arm_mm": round(best["gap_m"] * 1000, 1)})
        rows.append(row)
        print(json.dumps(row), flush=True)


if __name__ == "__main__":
    main()
