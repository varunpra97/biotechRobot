"""Where the reBot arm, standing on the bench, can put its gripper: a table by distance from the arm's axis.

    ../.venv-isaac/Scripts/python.exe fable_lab/scene_v3/robot/rebot_reach.py
"""
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
import layout3 as L3  # noqa: E402

K = L3.K
rng = np.random.default_rng(0)


def pose(p, z, yaw):
    z = np.array(z, float) / np.linalg.norm(z)
    x0 = np.cross([np.cos(yaw), np.sin(yaw), 0.0], z)
    if np.linalg.norm(x0) < 1e-6:
        x0 = np.cross([0.0, 0.0, 1.0], z)
    y = np.cross(z, x0 / np.linalg.norm(x0))
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2], T[:3, 3] = np.cross(y, z), y, z, p
    return T


def can(p, z, yaws=np.radians([0, 45, 90, 135])):
    return any(len(K.ik(pose(p, z, yaw), L3.TOOL, n_seeds=24, iters=60, rng=rng)) for yaw in yaws)


if __name__ == "__main__":
    R = np.arange(0.12, 0.62, 0.04)
    print("distance from the arm's axis, m:      " + " ".join(f"{r:.2f}" for r in R))
    for label, tilt in (("straight down", 0.0), ("30 deg from straight down, outward", 30.0), ("45 deg, outward", 45.0), ("60 deg, outward", 60.0)):
        for h in (0.05, 0.09, 0.13, 0.17, 0.21, 0.25):
            row = []
            for r in R:
                ok = 0
                for az in np.radians([-90, -45, 0, 45, 90]):
                    out = np.array([np.cos(az), np.sin(az), 0.0])
                    z = -np.cos(np.radians(tilt)) * np.array([0, 0, 1.0]) + np.sin(np.radians(tilt)) * out
                    ok += can(np.array([r * np.cos(az), r * np.sin(az), h]), z)
                row.append("  # " if ok == 5 else "  + " if ok else "  . ")
            print(f"{label:34s} {h * 1000:3.0f} mm up:" + " ".join(row))
