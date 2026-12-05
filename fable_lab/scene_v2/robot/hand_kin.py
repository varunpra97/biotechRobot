"""Kinematics of the LEAP Hand (16 joints: three fingers and a thumb, four joints each), read from its own URDF.

The model is the one released with the hand (github.com/leap-hand/LEAP_Hand_Sim, MIT licence, commit 150bc3d), kept
outside this repository in cad_source/leap_hand. Nothing here needs the simulator.

Names used here (the URDF's joints are just numbered "0" .. "15"):
    finger "index": joints 1, 0, 2, 3      "middle": 5, 4, 6, 7      "ring": 9, 8, 10, 11      "thumb": 12, 13, 14, 15
in the order base to tip. For the three fingers the first joint (1, 5, 9) curls the whole finger at the knuckle, the
second (0, 4, 8) swings it sideways, and the last two curl it. HAND_ORDER is the order used for a 16-vector of angles.
"""
from __future__ import annotations

import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

LEAP_DIR = Path(__file__).resolve().parents[4] / "cad_source" / "leap_hand" / "LEAP_Hand_Sim" / "assets" / "leap_hand"
FINGERS = {"index": ["1", "0", "2", "3"], "middle": ["5", "4", "6", "7"], "ring": ["9", "8", "10", "11"], "thumb": ["12", "13", "14", "15"]}
HAND_ORDER = [j for f in ("index", "middle", "ring", "thumb") for j in FINGERS[f]]
# centre of each fingertip's rounded end, in that fingertip link's own frame (metres; from _tip_points below)
TIP_CENTRE = {"index": (-0.0008, -0.0445, 0.0145), "middle": (-0.0008, -0.0445, 0.0145), "ring": (-0.0008, -0.0445, 0.0145),
              "thumb": (-0.0008, -0.0571, -0.0143)}
TIP_RADIUS = 0.010          # the rounded end is about 21 mm thick: its surface is about this far from the centre
TIP_LINK = {"index": "fingertip", "middle": "fingertip_2", "ring": "fingertip_3", "thumb": "thumb_fingertip"}


def _rpy(r, p, y):
    cr, sr, cp, sp, cy, sy = np.cos(r), np.sin(r), np.cos(p), np.sin(p), np.cos(y), np.sin(y)
    return np.array([[cy * cp, cy * sp * sr - sy * cr, cy * sp * cr + sy * sr],
                     [sy * cp, sy * sp * sr + cy * cr, sy * sp * cr - cy * sr],
                     [-sp, cp * sr, cp * cr]])


def _origin(e):
    o = e.find("origin")
    M = np.eye(4)
    if o is not None:
        M[:3, :3] = _rpy(*[float(v) for v in (o.get("rpy") or "0 0 0").split()])
        M[:3, 3] = [float(v) for v in (o.get("xyz") or "0 0 0").split()]
    return M


def _axis_rot(axis, a):
    x, y, z = axis
    c, s = np.cos(a), np.sin(a)
    C = 1 - c
    R = np.eye(4)
    R[:3, :3] = [[c + x * x * C, x * y * C - z * s, x * z * C + y * s],
                 [y * x * C + z * s, c + y * y * C, y * z * C - x * s],
                 [z * x * C - y * s, z * y * C + x * s, c + z * z * C]]
    return R


class Hand:
    def __init__(self, urdf=LEAP_DIR / "robot.urdf"):
        self.root = ET.parse(urdf).getroot()
        self.joints = {}
        for j in self.root.findall("joint"):
            lim = j.find("limit")
            self.joints[j.get("name")] = {"parent": j.find("parent").get("link"), "child": j.find("child").get("link"), "T": _origin(j),
                                          "axis": np.array([float(v) for v in j.find("axis").get("xyz").split()]),
                                          "lo": float(lim.get("lower")), "hi": float(lim.get("upper")), "effort": float(lim.get("effort"))}
        self.visual = {l.get("name"): (_origin(l.find("visual")), l.find("visual/geometry/mesh").get("filename")) for l in self.root.findall("link")}
        self.mass = {l.get("name"): float(l.find("inertial/mass").get("value")) for l in self.root.findall("link")}
        self.lo = np.array([self.joints[n]["lo"] for n in HAND_ORDER])
        self.hi = np.array([self.joints[n]["hi"] for n in HAND_ORDER])

    def fk(self, q):
        """Pose of every link in the palm's frame, for 16 angles in HAND_ORDER."""
        q = dict(zip(HAND_ORDER, np.asarray(q, float)))
        T = {"palm_lower": np.eye(4)}
        for names in FINGERS.values():
            for n in names:
                j = self.joints[n]
                T[j["child"]] = T[j["parent"]] @ j["T"] @ _axis_rot(j["axis"], q[n])
        return T

    def meshes(self, q):
        """[(link, trimesh in the palm's frame)] for drawing and measuring."""
        import trimesh
        out = []
        for link, T in self.fk(q).items():
            V, f = self.visual[link]
            m = trimesh.load(str(LEAP_DIR / f))
            m.apply_transform(T @ V)
            out.append((link, m))
        return out


if __name__ == "__main__":
    h = Hand()
    print("joint limits (deg):")
    for f, names in FINGERS.items():
        print(" ", f, [(n, round(float(np.degrees(h.joints[n]["lo"]))), round(float(np.degrees(h.joints[n]["hi"])))) for n in names])
    print("mass kg:", round(sum(h.mass.values()), 3))
    for label, q in (("all zero", np.zeros(16)),):
        lo = np.min([m.bounds[0] for _, m in h.meshes(q)], axis=0)
        hi = np.max([m.bounds[1] for _, m in h.meshes(q)], axis=0)
        print(label, "bounds mm", np.round(lo * 1000, 1).tolist(), np.round(hi * 1000, 1).tolist())
        for link, m in h.meshes(q):
            print("  ", link, np.round(m.bounds * 1000, 1).tolist())


# ---------------------------------------------------------------- fingertips, finger IK, grasp shapes
def _tip_points(h):
    """Centre of each fingertip's rounded end, in that fingertip link's own frame (from the mesh: the middle of the
    part within 12 mm of its far end, where 'far' is the direction the straight finger points)."""
    out = {}
    T = h.fk(np.zeros(16))
    for f, far in (("index", 0), ("middle", 0), ("ring", 0), ("thumb", 1)):
        m = dict(h.meshes(np.zeros(16)))[TIP_LINK[f]]
        v = m.vertices
        end = v[v[:, far] > v[:, far].max() - 0.012]
        c = (end.min(0) + end.max(0)) / 2
        out[f] = (np.linalg.inv(T[TIP_LINK[f]]) @ np.append(c, 1.0))[:3]
    return out


def tip(h, f, q4, tips=TIP_CENTRE):
    """Fingertip centre in the palm frame for one finger's four angles."""
    T = np.eye(4)
    for n, a in zip(FINGERS[f], q4):
        j = h.joints[n]
        T = T @ j["T"] @ _axis_rot(j["axis"], a)
    return (T @ np.append(tips[f], 1.0))[:3]


def finger_ik(h, f, target, tips=TIP_CENTRE, q0=None, iters=200):
    """Four angles putting finger f's tip centre at target (palm frame), staying near q0 and inside the limits.
    Returns (q4, miss in metres)."""
    lo = np.array([h.joints[n]["lo"] for n in FINGERS[f]]) + 0.03
    hi = np.array([h.joints[n]["hi"] for n in FINGERS[f]]) - 0.03
    q = np.clip(np.array(q0 if q0 is not None else (lo + hi) / 2, float), lo, hi)
    for _ in range(iters):
        p = tip(h, f, q, tips)
        e = np.asarray(target) - p
        if np.linalg.norm(e) < 2e-5:
            break
        J = np.zeros((3, 4))
        for k in range(4):
            d = np.zeros(4)
            d[k] = 1e-5
            J[:, k] = (tip(h, f, q + d, tips) - p) / 1e-5
        q = np.clip(q + J.T @ np.linalg.solve(J @ J.T + 1e-6 * np.eye(3), e) * 0.7, lo, hi)
    return q, float(np.linalg.norm(np.asarray(target) - tip(h, f, q, tips)))


def find_pinch(h, tips):
    """A point in front of the palm that the thumb and the index tip can both reach with the most joint room,
    their tips meeting there. Returns (point, q_index, q_thumb, least room in rad)."""
    best = None
    for x in np.arange(-0.02, 0.09, 0.01):
        for y in np.arange(-0.03, 0.07, 0.01):
            for z in np.arange(-0.13, -0.03, 0.01):
                p = np.array([x, y, z])
                qi, ei = finger_ik(h, "index", p, tips, iters=60)
                if ei > 5e-4:
                    continue
                qt, et = finger_ik(h, "thumb", p, tips, iters=60)
                if et > 5e-4:
                    continue
                room = min(min(qi - h.lo[0:4]), min(h.hi[0:4] - qi), min(qt - h.lo[12:16]), min(h.hi[12:16] - qt))
                if best is None or room > best[3]:
                    best = (p, qi, qt, room)
    return best


if __name__ == "__main__":
    h = Hand()
    tips = _tip_points(h)
    print("tip centres in their links (mm):", {k: np.round(v * 1000, 1).tolist() for k, v in tips.items()})
    print("tip centres in the palm frame at zero (mm):", {f: np.round(tip(h, f, np.zeros(4), tips) * 1000, 1).tolist() for f in FINGERS})
    p, qi, qt, room = find_pinch(h, tips)
    print("pinch point (mm)", np.round(p * 1000, 1).tolist(), "index", np.round(qi, 3).tolist(), "thumb", np.round(qt, 3).tolist(), "room deg", round(float(np.degrees(room)), 1))
