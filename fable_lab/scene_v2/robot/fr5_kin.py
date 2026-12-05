"""Fairino FR5 kinematics (numpy): forward kinematics, Jacobian, and a batched numerical inverse.

The chain is copied from the maker's URDF (fairino_description/urdf/fairino5_v6.urdf in
github.com/FAIR-INNOVATION/frcobot_ros2, commit eb6d7ce of 2026-10-30): six revolute joints, each about its own z.
The flange face is 0.099 m along wrist3's z (top of the wrist3 mesh).

This is inverse kinematics. It is used here to decide where the robot stands and what it can reach; whether any
skill may use it near contact is a separate decision.
"""
from __future__ import annotations

import numpy as np

# (xyz, rpy) of each joint's frame in its parent, and the joint limits (rad)
JOINTS = [
    ((0.0, 0.0, 0.0), (0.0, 0.0, 0.0), (-3.0543, 3.0543)),
    ((0.0, 0.0, 0.152), (1.5708, 0.0, 0.0), (-4.6251, 1.4835)),
    ((-0.425, 0.0, 0.0), (0.0, 0.0, 0.0), (-2.8274, 2.8274)),
    ((-0.39501, 0.0, 0.0), (0.0, 0.0, 0.0), (-4.6251, 1.4835)),
    ((0.0, 0.0, 0.1021), (1.5708, 0.0, 0.0), (-3.0543, 3.0543)),
    ((0.0, 0.0, 0.102), (-1.5708, 0.0, 0.0), (-3.0543, 3.0543)),
]
FLANGE_Z = 0.099
# Working limits: 0.25 rad (14 degrees) inside the maker's limits. In the simulator a joint commanded within about
# 10 degrees of its limit stopped about 1.5 degrees short of its command (seen on joints 4 and 6), which put a tool
# point 3 mm off. Staying clear of that zone keeps the arm where it is commanded.
LIMIT_MARGIN = 0.25
LO = np.array([j[2][0] for j in JOINTS]) + LIMIT_MARGIN
HI = np.array([j[2][1] for j in JOINTS]) - LIMIT_MARGIN
LINK_RADIUS = (0.075, 0.062, 0.062, 0.045, 0.045, 0.045)      # generous radii of the links, for clearance checks


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


_FIXED = []
for xyz, rpy, _ in JOINTS:
    T = np.eye(4)
    T[:3, :3], T[:3, 3] = _rpy(*rpy), xyz
    _FIXED.append(T)


def _rotz(q):
    """(N,) angles -> (N, 4, 4)."""
    c, s = np.cos(q), np.sin(q)
    T = np.zeros((len(q), 4, 4))
    T[:, 0, 0], T[:, 0, 1], T[:, 1, 0], T[:, 1, 1], T[:, 2, 2], T[:, 3, 3] = c, -s, s, c, 1.0, 1.0
    return T


def fk(q, tool=None, base=None):
    """q: (N, 6). Returns (T_tcp (N,4,4), frames (N,7,4,4): the 6 joint frames and the flange) in the frame `base`
    is given in (4x4, default identity). tool: 4x4 from the flange to the tool centre point."""
    q = np.atleast_2d(np.asarray(q, float))
    T = np.broadcast_to(np.eye(4) if base is None else base, (len(q), 4, 4)).copy()
    frames = []
    for i in range(6):
        T = T @ _FIXED[i] @ _rotz(q[:, i])
        frames.append(T)
    F = np.eye(4)
    F[2, 3] = FLANGE_Z
    T = T @ F
    frames.append(T)
    return (T if tool is None else T @ tool), np.stack(frames, axis=1)


def jacobian(q, tool=None, base=None):
    """Geometric Jacobian (N, 6, 6) of the tool centre point: rows 0-2 linear, 3-5 angular."""
    T, fr = fk(q, tool, base)
    p = T[:, :3, 3]
    J = np.zeros((len(T), 6, 6))
    for i in range(6):
        z = fr[:, i, :3, 2]
        J[:, :3, i] = np.cross(z, p - fr[:, i, :3, 3])
        J[:, 3:, i] = z
    return J, T


def _rot_err(R, Rd):
    """Rotation vector taking R to Rd, (N, 3)."""
    E = Rd @ np.swapaxes(R, 1, 2)
    v = 0.5 * np.stack([E[:, 2, 1] - E[:, 1, 2], E[:, 0, 2] - E[:, 2, 0], E[:, 1, 0] - E[:, 0, 1]], axis=1)
    s = np.linalg.norm(v, axis=1)
    c = np.clip((np.trace(E, axis1=1, axis2=2) - 1.0) / 2.0, -1.0, 1.0)
    ang = np.arctan2(s, c)
    return v * (ang / np.maximum(s, 1e-12))[:, None]


def ik(T_des, tool=None, base=None, seeds=None, n_seeds=48, iters=120, rng=None, pos_tol=2e-4, rot_tol=3e-3):
    """All distinct joint solutions found for one target pose T_des (4x4).
    Damped least squares from many starts at once; joint limits enforced. Returns (M, 6), possibly empty."""
    rng = rng or np.random.default_rng(0)
    q = rng.uniform(np.maximum(LO, -np.pi), np.minimum(HI, np.pi), size=(n_seeds, 6)) if seeds is None else np.array(seeds, float)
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
