"""The LEAP Hand with XELA uSkin touch sensors ("LeapXELA"): its geometry, kinematics and the place of every taxel.

Source: the leapXela-in-hand-manipulation project (MIT licence, commit aec9809), kept outside this repository in
cad_source/leap_xela. Read from it:
    LeapXELA_Hardware_ws/leapXela_with_4_4_markers/robot.xml   the hand with its sensor pads (bodies, joints, masses, meshes)
    leapxela/hardware/leapXela_pointcloud/4_4_sites.json       where the eleven 4x4 pads sit
    leapxela/hardware/leapXela_pointcloud/4_6_sites.json       where the three 4x6 palm pads sit
    leapxela/hardware/leapXela_pointcloud/fingertip_magnet_pose.json   the 30 taxels of a curved fingertip sensor
    leapxela/hardware/ros_ws/.../leap_sensor_taxel_map.json    which hardware taxel number is where
The taxel placement follows that project's leapxela/taxel_layout.py. Nothing here needs the simulator.

368 taxels: 4 fingertips x 30 (curved), 11 pads x 16 (4x4, pitch 4.25 x 4.70 mm: three under the fingers' roots on
the palm, two on each finger, two on the thumb), 3 palm pads x 24 (4x6, pitch 7.25 mm). Every taxel measures force
along three axes: its own z (pressing in) and x, y (shear along the skin).

Same interface as hand_kin (the plain LEAP Hand): FINGERS, HAND_ORDER, TIP_LINK, TIP_CENTRE, Hand, tip, finger_ik.
The palm frame is this model's root: straight fingers point along +z, the palm's face looks along -y, the index is
on the +x side.
"""
from __future__ import annotations

import json
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

XELA_DIR = Path(__file__).resolve().parents[4] / "cad_source" / "leap_xela" / "leapXela-in-hand-manipulation"
MODEL_DIR = XELA_DIR / "LeapXELA_Hardware_ws" / "leapXela_with_4_4_markers"
MESH_DIR = MODEL_DIR / "assets"
CLOUD_DIR = XELA_DIR / "leapxela" / "hardware" / "leapXela_pointcloud"
TAXEL_MAP = XELA_DIR / "leapxela" / "hardware" / "ros_ws" / "src" / "xela_data_collection" / "xela_data_collection" / "leap_sensor_taxel_map.json"

FINGERS = {"index": ["if_mcp", "if_rot", "if_pip", "if_dip"], "middle": ["mf_mcp", "mf_rot", "mf_pip", "mf_dip"],
           "ring": ["rf_mcp", "rf_rot", "rf_pip", "rf_dip"], "thumb": ["th_cmc", "th_axl", "th_mcp", "th_ipl"]}
HAND_ORDER = [j for f in ("index", "middle", "ring", "thumb") for j in FINGERS[f]]
ROOT = "leap_hand_xela_back_cover"
TIP_LINK = {"index": "fingertop_unfied_3", "middle": "fingertop_unfied_2", "ring": "fingertop_unfied", "thumb": "thfingertip_unified"}
SERVO_NM = 0.95             # the LEAP Hand's servos (this hand is a LEAP Hand with skins; its own files give no figure)
SKIP_MESH = ("4_4_origin",)  # 5 mm marker cubes that only show where a pad's frame is

# ---- the sensor (XELA uSkin, three-axis magnetic taxels under a soft skin)
N_TAXELS = 368
TAXEL_RANGE_N = 14.7        # largest force one taxel reports                                   [reseller's figure]
TAXEL_STEP_N = 0.001        # smallest step it reports                                         [reseller's figure]
PITCH_44 = (4.25e-3, 4.70e-3)
PITCH_46 = (7.25e-3, 7.25e-3)
GRID_Z = 5.0e-3             # taxels sit this far above a pad's base frame: on the skin's surface
# what each patch is called in the state, and (finger key, patch key) in the hardware taxel map
PATCHES = {"4_4_3": ("index root", "IF", "fourth"), "4_4_8": ("index base", "IF", "third"), "4_4_9": ("index middle", "IF", "second"), "tip_if": ("index tip", "IF", "tip"),
           "4_4_1": ("middle root", "MF", "fourth"), "4_4_6": ("middle base", "MF", "third"), "4_4_7": ("middle middle", "MF", "second"), "tip_mf": ("middle tip", "MF", "tip"),
           "4_4_2": ("ring root", "RF", "fourth"), "4_4_4": ("ring base", "RF", "third"), "4_4_5": ("ring middle", "RF", "second"), "tip_rf": ("ring tip", "RF", "tip"),
           "4_4_10": ("thumb base", "TH", "third"), "4_4_11": ("thumb pad", "TH", "second"), "tip_th": ("thumb tip", "TH", "tip"),
           "4_6_1": ("palm lower", "Palm", "down_left"), "4_6_3": ("palm middle", "Palm", "up_left"), "4_6_2": ("palm upper", "Palm", "up_right")}
TIP_ROWS = (2, 4, 6, 6, 6, 6)       # how a fingertip's 30 taxels are laid out, row by row from the very tip


def quat_R(q):
    w, x, y, z = np.asarray(q, float) / np.linalg.norm(q)
    return np.array([[1 - 2 * (y * y + z * z), 2 * (x * y - w * z), 2 * (x * z + w * y)],
                     [2 * (x * y + w * z), 1 - 2 * (x * x + z * z), 2 * (y * z - w * x)],
                     [2 * (x * z - w * y), 2 * (y * z + w * x), 1 - 2 * (x * x + y * y)]])


def _T(pos, quat):
    T = np.eye(4)
    T[:3, :3] = quat_R(quat)
    T[:3, 3] = pos
    return T


def _vec(s, default):
    return [float(v) for v in (s or default).split()]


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
    def __init__(self, xml=MODEL_DIR / "robot.xml"):
        root = ET.parse(xml).getroot()
        files = {Path(m.get("file")).stem: m.get("file") for m in root.find("asset").findall("mesh")}
        rgba = {m.get("name"): m.get("rgba") for m in root.find("asset").findall("material")}
        self.joints, self.links = {}, {}

        def walk(b, parent):
            name = b.get("name")
            i = b.find("inertial")
            geoms = []
            for g in b.findall("geom"):
                if g.get("class") == "visual" and g.get("mesh") not in SKIP_MESH:
                    geoms.append({"mesh": g.get("mesh"), "file": files[g.get("mesh")], "T": _T(_vec(g.get("pos"), "0 0 0"), _vec(g.get("quat"), "1 0 0 0")),
                                  "rgba": rgba.get(g.get("material"), "0.8 0.8 0.8 1")})
            self.links[name] = {"mass": float(i.get("mass")), "com": np.array(_vec(i.get("pos"), "0 0 0")),
                                "inertia": _vec(i.get("fullinertia"), "0 0 0 0 0 0"), "geoms": geoms}     # ixx iyy izz ixy ixz iyz
            j = b.find("joint")
            if j is not None:
                lo, hi = _vec(j.get("range"), "0 0")
                self.joints[j.get("name")] = {"parent": parent, "child": name, "T": _T(_vec(b.get("pos"), "0 0 0"), _vec(b.get("quat"), "1 0 0 0")),
                                              "axis": np.array(_vec(j.get("axis"), "0 0 1")), "lo": lo, "hi": hi, "effort": SERVO_NM}
            for c in b.findall("body"):
                walk(c, name)

        walk(root.find("worldbody").find("body"), None)
        self.mass = {n: l["mass"] for n, l in self.links.items()}
        self.lo = np.array([self.joints[n]["lo"] for n in HAND_ORDER])
        self.hi = np.array([self.joints[n]["hi"] for n in HAND_ORDER])
        self.link_of = {"palm": ROOT}      # the names the sensor files use for the links
        for f, k in (("if", "index"), ("mf", "middle"), ("rf", "ring")):
            self.link_of[f + "_px"], self.link_of[f + "_md"], self.link_of[f + "_ds"] = (self.joints[n]["child"] for n in FINGERS[k][1:])
        self.link_of["th_px"], self.link_of["th_ds"] = self.joints["th_mcp"]["child"], self.joints["th_ipl"]["child"]

    def fk(self, q):
        """Pose of every link in the palm's frame, for 16 angles in HAND_ORDER."""
        q = dict(zip(HAND_ORDER, np.asarray(q, float)))
        T = {ROOT: np.eye(4)}
        for names in FINGERS.values():
            for n in names:
                j = self.joints[n]
                T[j["child"]] = T[j["parent"]] @ j["T"] @ _axis_rot(j["axis"], q[n])
        return T

    def meshes(self, q):
        """[(link, mesh name, trimesh in the palm's frame)] for drawing and measuring."""
        import trimesh
        out = []
        for link, T in self.fk(q).items():
            for g in self.links[link]["geoms"]:
                m = trimesh.load(str(MESH_DIR / g["file"]))
                m.apply_transform(T @ g["T"])
                out.append((link, g["mesh"], m))
        return out


def taxels(h):
    """Every taxel: a list of 368 dicts in hardware order (index = hardware taxel number), each with
    patch (key of PATCHES), name, link, row, col (place in its patch's map), T (4x4 pose in its link's frame:
    z points out of the skin, x and y lie along it)."""
    s44 = json.loads((CLOUD_DIR / "4_4_sites.json").read_text())
    s46 = json.loads((CLOUD_DIR / "4_6_sites.json").read_text())
    tipj = json.loads((CLOUD_DIR / "fingertip_magnet_pose.json").read_text())
    hw = json.loads(TAXEL_MAP.read_text())
    flip = _T((0, 0, 0), (0.0, 0.0, 1.0, 0.0))      # the pad's frame turned about y by pi so that z points out of the skin
    out = [None] * N_TAXELS
    for patch, (name, fk, pk) in PATCHES.items():
        rows = hw[fk][pk]
        if patch.startswith("tip_"):
            f = patch[4:]
            B = _T(tipj[f + "_pointcloud_base_frame"]["pos"], tipj[f + "_pointcloud_base_frame"]["quat"])
            ids = [i for r in range(1, 7) for i in rows[str(r)]]
            place = [(r, c) for r, n in enumerate(TIP_ROWS) for c in range(n)]
            for k, i in enumerate(ids):
                rel = tipj[str(k + 1)]
                out[i] = {"patch": patch, "name": name, "link": h.link_of[f + "_ds"], "row": place[k][0], "col": place[k][1], "T": B @ _T(rel["pos"], rel["quat"])}
        else:
            base = (s44 if patch.startswith("4_4") else s46)[patch + "_base_frame"]
            B = _T(base["pos"], base["quat"])
            (ox, oy), (px, py) = ((4.25e-3, 4.70e-3), PITCH_44) if patch.startswith("4_4") else ((4.55e-3, 4.43e-3), PITCH_46)
            for r in range(len(rows)):
                for m, i in enumerate(rows[str(r + 1)]):
                    c = 3 - m
                    out[i] = {"patch": patch, "name": name, "link": h.link_of[base["parent"]], "row": r, "col": c,
                              "T": B @ _T((ox + r * px, oy + c * py, GRID_Z), (1, 0, 0, 0)) @ flip}
    assert all(t is not None for t in out), "the taxel map does not cover 0..367"
    return out


# ---------------------------------------------------------------- fingertips, finger IK
TIP_CENTRE = {}             # set at the bottom of this file


def tip(h, f, q4, tips=None):
    """Fingertip touch point (TIP_CENTRE) in the palm frame for one finger's four angles."""
    T = np.eye(4)
    for n, a in zip(FINGERS[f], q4):
        j = h.joints[n]
        T = T @ j["T"] @ _axis_rot(j["axis"], a)
    return (T @ np.append((tips or TIP_CENTRE)[f], 1.0))[:3]


def tip_frame(h, f, q4):
    """4x4 pose of finger f's fingertip link in the palm frame."""
    T = np.eye(4)
    for n, a in zip(FINGERS[f], q4):
        j = h.joints[n]
        T = T @ j["T"] @ _axis_rot(j["axis"], a)
    return T


def finger_ik(h, f, target, tips=None, q0=None, iters=200):
    """Four angles putting finger f's touch point at target (palm frame), staying near q0 and inside the limits.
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


# Each fingertip's sensing skin is half a cylinder about 16 mm in radius and 30 mm long that narrows and rounds off
# toward the finger's end; its taxels sit about 2 mm under the surface and cover the pulp and both sides. The pulp
# faces along the fingertip link's +x; the finger's end is toward -y. TIP_CENTRE is the point on that cylinder's axis
# 17 mm from the finger's end (12 mm nearer the end than the cylinder's middle), where the skin is 15.3 mm from the
# axis: the place a small thing is pinched with. Measured from the taxel poses and the mesh.
TIP_CENTRE = {"index": (-0.00137, -0.0470, 0.0145), "middle": (-0.00137, -0.0470, 0.0145), "ring": (-0.00137, -0.0470, 0.0145),
              "thumb": (-0.00137, -0.0520, 0.0145)}
TIP_RADIUS = 0.0153
TIP_END = 0.017             # the finger reaches this far beyond TIP_CENTRE
TIP_NORMAL = (1.0, 0.0, 0.0)
TIP_STRIPS = (5, 4, 6, 6, 4, 5)     # a fingertip's 30 taxels: six strips around the finger, each listed from the finger's end


def facing_ik(h, f, target, face, q0, rounds=25, margin=0.15, enough=0.985):
    """Like finger_ik, but of all the poses that put the touch point at target, take the one whose pulp looks most
    squarely along `face` (a unit vector in the palm frame). Returns (q4, miss in metres, cosine of the angle
    between the pulp's direction and face)."""
    lo = np.array([h.joints[n]["lo"] for n in FINGERS[f]]) + margin      # keep this much room on every joint
    hi = np.array([h.joints[n]["hi"] for n in FINGERS[f]]) - margin
    face = np.asarray(face, float)
    nrm = np.array(TIP_NORMAL)

    def cos(q):
        return float((tip_frame(h, f, q)[:3, :3] @ nrm) @ face)

    q, miss = finger_ik(h, f, target, q0=q0)
    step = 0.08
    for _ in range(rounds):
        p = tip(h, f, q)
        J = np.zeros((3, 4))
        for k in range(4):
            d = np.zeros(4)
            d[k] = 1e-5
            J[:, k] = (tip(h, f, q + d) - p) / 1e-5
        v = np.linalg.svd(J)[2][-1]                 # the one way the joints can move without moving the touch point
        best = (cos(q), q, miss)
        if best[0] >= enough:
            break
        for s in (step, -step):
            q2, m2 = finger_ik(h, f, target, q0=np.clip(q + s * v, lo, hi), iters=60)
            if m2 < 5e-4 and cos(q2) > best[0] + 1e-4 and np.all(q2 >= lo) and np.all(q2 <= hi):
                best = (cos(q2), q2, m2)
        if best[1] is q:
            step /= 2
            if step < 0.005:
                break
        q, miss = best[1], best[2]
    return q, miss, cos(q)
