"""Seeed Studio reBot Arm B601-RS kinematics (numpy): forward kinematics, Jacobian, and a batched numerical inverse.

The chain is copied from the maker's URDF (Rebot_Arm_description/RS/urdf/ReBot_Arm_RS.urdf in
github.com/Seeed-Projects/reBot-DevArm, commit 198e5a3 of 2026-11-13, CERN-OHL-W-2.0), kept outside this repository
in cad_source/rebot_arm: six revolute joints, each about its own +z or -z, then the gripper body fixed to link 6.
Same functions as scene_v2/robot/fr5_kin.py. Frames returned by fk: base, link1 .. link6 (7 of them).
"""
from __future__ import annotations

from pathlib import Path

import numpy as np

REBOT_DIR = Path(__file__).resolve().parents[4] / "cad_source" / "rebot_arm" / "reBot-DevArm" / "Rebot_Arm_description"
URDF = REBOT_DIR / "RS" / "urdf" / "ReBot_Arm_RS.urdf"

# (xyz, rpy) of each joint's frame in its parent, the sign of its axis (about z), and its limits (rad), from the URDF
JOINTS = [
    ((-0.00034283, -0.00098683, 0.075), (0.0, 0.0, 0.0), -1.0, (-2.8, 2.8)),
    ((0.020343, 0.027237, 0.07), (-1.5708, 0.0, 0.0), 1.0, (0.0, 3.14)),
    ((-0.236, 0.0, 0.0), (0.0, 0.0, 0.0), -1.0, (0.0, 3.14)),
    ((0.228, -0.072746, 0.0045), (0.0, 0.0, 0.0), -1.0, (-1.57, 1.57)),
    ((0.087, -0.048, -0.03075), (-1.5708, 0.0, 0.0), -1.0, (-1.57, 1.57)),
    ((0.0365, 0.0, 0.048), (0.0, 1.5708, 0.0), -1.0, (-3.14, 3.14)),
]
GRIPPER_XYZ, GRIPPER_RPY = (0.0, 0.0, 0.16621), (3.1416, -1.5708, 0.0)      # the gripper body's frame in link 6
EFFORT = (36.0, 36.0, 36.0, 14.0, 14.0, 14.0)                               # N m, the URDF's limits
LIMIT_MARGIN = 0.10         # rad kept clear of every limit
LO = np.array([j[3][0] for j in JOINTS]) + LIMIT_MARGIN
HI = np.array([j[3][1] for j in JOINTS]) - LIMIT_MARGIN


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _fixed(xyz, rpy):
    T = np.eye(4)
    T[:3, :3] = _rpy(*rpy)
    T[:3, 3] = xyz
    return T


_FIXED = [_fixed(j[0], j[1]) for j in JOINTS]
_SIGN = np.array([j[2] for j in JOINTS])
GRIPPER = _fixed(GRIPPER_XYZ, GRIPPER_RPY)      # link 6 -> gripper body ("gripper_end" in the URDF)


def _rotz(q):
    c, s = np.cos(q), np.sin(q)
    T = np.zeros(q.shape + (4, 4))
    T[..., 0, 0], T[..., 0, 1], T[..., 1, 0], T[..., 1, 1] = c, -s, s, c
    T[..., 2, 2] = T[..., 3, 3] = 1.0
    return T


def fk(q, tool=None, base=None):
    """q: (N, 6). tool: 4x4 in link 6's frame. Returns (T (N, 4, 4) of the tool, frames (N, 7, 4, 4): base, link1..6)."""
    q = np.atleast_2d(np.asarray(q, float))
    T = np.broadcast_to(np.eye(4) if base is None else base, (len(q), 4, 4)).copy()
    frames = [T.copy()]
    for k in range(6):
        T = T @ _FIXED[k] @ _rotz(_SIGN[k] * q[:, k])
        frames.append(T.copy())
    return (T if tool is None else T @ tool), np.stack(frames, axis=1)


def jacobian(q, tool=None, base=None):
    """Geometric Jacobian (N, 6, 6) of the tool point (linear rows first), and the tool pose (N, 4, 4)."""
    T, fr = fk(q, tool, base)
    p = T[:, :3, 3]
    J = np.zeros((len(T), 6, 6))
    for k in range(6):
        z = fr[:, k + 1, :3, 2] * _SIGN[k]
        J[:, :3, k] = np.cross(z, p - fr[:, k + 1, :3, 3])
        J[:, 3:, k] = z
    return J, T


def _rot_err(R, Rd):
    E = Rd @ np.swapaxes(R, 1, 2)
    v = np.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], axis=1) / 2
    s = np.linalg.norm(v, axis=1)
    c = (np.trace(E, axis1=1, axis2=2) - 1) / 2
    ang = np.arctan2(s, c)
    return v * (ang / np.maximum(s, 1e-12))[:, None]


def ik(T_des, tool=None, base=None, seeds=None, n_seeds=48, iters=120, rng=None, pos_tol=2e-4, rot_tol=3e-3):
    """All distinct joint solutions found for one target pose T_des (4x4).
    Damped least squares from many starts at once; joint limits enforced. Returns (M, 6), possibly empty."""
    rng = rng or np.random.default_rng(0)
    q = rng.uniform(LO, HI, size=(n_seeds, 6)) if seeds is None else np.array(seeds, float)
    Rd = np.broadcast_to(T_des[:3, :3], (len(q), 3, 3))
    for _ in range(iters):
        J, T = jacobian(q, tool, base)
        e = np.concatenate([T_des[:3, 3] - T[:, :3, 3], _rot_err(T[:, :3, :3], Rd)], axis=1)
        JT = np.swapaxes(J, 1, 2)
        dq = np.einsum("nij,nj->ni", JT, np.linalg.solve(J @ JT + 1e-4 * np.eye(6), e[..., None])[..., 0])
        step = np.linalg.norm(dq, axis=1, keepdims=True)
        q = np.clip(q + dq * np.minimum(1.0, 0.5 / np.maximum(step, 1e-9)), LO, HI)
    T, _ = fk(q, tool, base)
    ok = (np.linalg.norm(T[:, :3, 3] - T_des[:3, 3], axis=1) < pos_tol) & (np.linalg.norm(_rot_err(T[:, :3, :3], Rd), axis=1) < rot_tol)
    out = []
    for s in q[ok]:
        if not any(np.abs(s - o).max() < 0.05 for o in out):
            out.append(s)
    return np.array(out).reshape(-1, 6)
