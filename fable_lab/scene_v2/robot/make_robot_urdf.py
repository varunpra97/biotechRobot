"""Write one URDF for the whole scene-2 robot:

    rail (fixed to the floor) -> carriage (slides along x) -> column -> lift (slides up/down) with the cross beam
    -> two Fairino FR5 arms -> right arm: tool changer + small parallel gripper with two slim fingers
                               left arm:  tool changer + lid tool (suction cup, hook, press pad)

The two arms are copies of the maker's FR5 description (fairino5_v6.urdf, read from the folder it was fetched into;
not copied into this repository because the maker declares no licence). Everything else is described here with
simple shapes at the sizes in layout2.py and cad/params.py; the fingers use the CAD mesh assets/finger.obj.

Joints (17): rail_x, lift_z, L_j1..L_j6, R_j1..R_j6, R_finger_a, R_finger_b, L_ejector.

Usage (any Python):
    python fable_lab/scene_v2/robot/make_robot_urdf.py --mount upright --out <folder>
"""
from __future__ import annotations

import argparse
import os
import copy
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import layout2 as L  # noqa: E402
from layout2 import P  # noqa: E402

FR5_DIR = Path(r"C:\Users\varun\workspace\BiotechRobot\cad_source\fairino\frcobot_ros2\fairino_description")
MM = 0.001
CARRIAGE = (0.50, 0.42, 0.30)          # x, y, z size of the base that rides the rail
COLUMN = (0.16, 0.16)                  # column cross-section; it stands behind the arms
BEAM = (2 * L.ARM_DX + 0.20, 0.14, 0.06)
GRIPPER = (0.050, 0.026, 0.095)        # body of a small electric parallel gripper (DH PGE-50-26 class)
CHANGER_H, CHANGER_R = 0.030, 0.032    # tool changer (TripleA WINGMAN class)
FINGER_STROKE = 0.013                  # per finger


def el(parent, tag, **attrs):
    e = ET.SubElement(parent, tag)
    for k, v in attrs.items():
        e.set(k, v if isinstance(v, str) else " ".join(f"{x:.6g}" for x in np.atleast_1d(v)))
    return e


def box_inertia(m, x, y, z):
    return m / 12 * (y * y + z * z), m / 12 * (x * x + z * z), m / 12 * (x * x + y * y)


def link(robot, name, mass, shapes, com=(0, 0, 0), size_for_inertia=(0.1, 0.1, 0.1), collide=True):
    """shapes: [(kind, dims, xyz, rpy, rgba)], kind 'box' (x, y, z) or 'cyl' (radius, length) or 'mesh' (file)."""
    l = el(robot, "link", name=name)
    i = el(l, "inertial")
    el(i, "origin", xyz=com, rpy=(0, 0, 0))
    el(i, "mass", value=f"{mass:.6g}")
    ixx, iyy, izz = box_inertia(mass, *size_for_inertia)
    el(i, "inertia", ixx=f"{ixx:.6g}", ixy="0", ixz="0", iyy=f"{iyy:.6g}", iyz="0", izz=f"{izz:.6g}")
    for k, (kind, dims, xyz, rpy, rgba) in enumerate(shapes):
        for tag in (("visual", "collision") if collide else ("visual",)):
            if tag == "collision" and kind == "mesh":
                continue
            v = el(l, tag, name=f"{name}_{tag}_{k}")
            el(v, "origin", xyz=xyz, rpy=rpy)
            g = el(v, "geometry")
            if kind == "box":
                el(g, "box", size=dims)
            elif kind == "cyl":
                el(g, "cylinder", radius=f"{dims[0]:.6g}", length=f"{dims[1]:.6g}")
            else:
                el(g, "mesh", filename=str(dims))
            if tag == "visual":
                m = el(v, "material", name=f"{name}_mat_{k}")
                el(m, "color", rgba=rgba)
    return l


def joint(robot, name, kind, parent, child, xyz=(0, 0, 0), rpy=(0, 0, 0), axis=None, limit=None):
    j = el(robot, "joint", name=name, type=kind)
    el(j, "origin", xyz=xyz, rpy=rpy)
    el(j, "parent", link=parent)
    el(j, "child", link=child)
    if axis is not None:
        el(j, "axis", xyz=axis)
    if limit is not None:
        el(j, "limit", lower=f"{limit[0]:.6g}", upper=f"{limit[1]:.6g}", effort=f"{limit[2]:.6g}", velocity=f"{limit[3]:.6g}")
    return j


def rpy_of(R):
    """Fixed-axis roll, pitch, yaw of a rotation matrix (URDF convention), including the case pitch = +-90 degrees
    (an arm mounted sideways), where roll and yaw are not separately defined: yaw is then taken as zero."""
    if abs(R[2, 0]) > 1.0 - 1e-9:
        if R[2, 0] < 0:
            return (math.atan2(R[0, 1], R[1, 1]), math.pi / 2, 0.0)
        return (math.atan2(-R[0, 1], R[1, 1]), -math.pi / 2, 0.0)
    return (math.atan2(R[2, 1], R[2, 2]), math.atan2(-R[2, 0], math.hypot(R[2, 1], R[2, 2])), math.atan2(R[1, 0], R[0, 0]))


def add_arm(robot, prefix, parent, T):
    """Copy the FR5 chain under `parent` with its base at pose T (4x4 in the parent's frame)."""
    src = ET.parse(FR5_DIR / "urdf" / "fairino5_v6.urdf").getroot()
    for l in src.findall("link"):
        l = copy.deepcopy(l)
        l.set("name", prefix + l.get("name"))
        for bad in l.findall("collision/origins"):            # a typo in the maker's file: unknown tag
            bad.tag = "origin"
        for k, v in enumerate(l.findall("visual") + l.findall("collision")):
            v.set("name", f"{l.get('name')}_{v.tag}_{k}")
        robot.append(l)
    for j in src.findall("joint"):
        j = copy.deepcopy(j)
        j.set("name", prefix + j.get("name"))
        j.find("parent").set("link", prefix + j.find("parent").get("link"))
        j.find("child").set("link", prefix + j.find("child").get("link"))
        robot.append(j)
    joint(robot, prefix + "mount", "fixed", parent, prefix + "base_link", xyz=T[:3, 3], rpy=rpy_of(T[:3, :3]))


def add_leap_hand(robot, prefix, tool, alu, dark):
    """A LEAP Hand (right-hand model on both arms for now) palm-down on the flange, its 16 joints named
    <prefix>h<urdf joint number>, links <prefix>hand_<urdf link>; plus the wrist camera on a bracket beside it."""
    import hand_kin as HK
    h = HK.Hand()
    P = L.palm_in_tool()
    z_back = 0.030 + L.HAND_ADAPTER_H
    ex, ey, ez = L.HAND_CAM_EYE
    yaw = math.atan2(ey, ex)
    reach = math.hypot(ex, ey)
    link(robot, tool, 0.20, [("cyl", (CHANGER_R, CHANGER_H), (0, 0, CHANGER_H / 2), (0, 0, 0), alu),
                             ("box", (0.090, 0.090, L.HAND_ADAPTER_H), (0.0, 0.0, CHANGER_H + L.HAND_ADAPTER_H / 2), (0, 0, 0), alu),
                             ("box", (reach - 0.03, 0.022, 0.006), (ex * 0.5, ey * 0.5, z_back - 0.003), (0, 0, yaw), alu),       # camera bracket
                             ("box", (0.006, 0.022, max(0.004, ez - 0.024 - z_back)), (ex, ey, (z_back + max(z_back + 0.004, ez - 0.024)) / 2), (0, 0, yaw), alu),   # down to the housing's top, never in front of the lens
                             ("box", (0.042, 0.042, 0.023), (ex, ey, ez - 0.012), (0, 0, yaw), dark)],                            # camera housing
         com=(0, 0, 0.02), size_for_inertia=(0.09, 0.09, 0.04))
    pre = prefix + "hand_"
    for l in h.root.findall("link"):
        name = pre + l.get("name")
        e = el(robot, "link", name=name)
        i = el(e, "inertial")
        el(i, "origin", xyz=(0, 0, 0), rpy=(0, 0, 0))
        m = h.mass[l.get("name")]
        el(i, "mass", value=f"{m:.6g}")
        ixx, iyy, izz = box_inertia(m, 0.03, 0.03, 0.04)
        el(i, "inertia", ixx=f"{ixx:.6g}", ixy="0", ixz="0", iyy=f"{iyy:.6g}", iyz="0", izz=f"{izz:.6g}")
        o = l.find("visual/origin")
        for tag in ("visual", "collision"):
            v = el(e, tag, name=f"{name}_{tag}")
            el(v, "origin", xyz=o.get("xyz"), rpy=o.get("rpy"))
            el(el(v, "geometry"), "mesh", filename="package://leap_hand/" + l.find("visual/geometry/mesh").get("filename"))
            if tag == "visual":
                el(el(v, "material", name=f"{name}_mat"), "color", rgba="0.20 0.20 0.22 1" if "palm" in name or "mcp" in name else "0.85 0.85 0.87 1")
    joint(robot, pre + "mount", "fixed", tool, pre + "palm_lower", xyz=tuple(P[:3, 3]), rpy=rpy_of(P[:3, :3]))
    for n, j in h.joints.items():
        e = el(robot, "joint", name=f"{prefix}h{n}", type="revolute")
        Tj = j["T"]
        el(e, "origin", xyz=tuple(Tj[:3, 3]), rpy=rpy_of(Tj[:3, :3]))
        el(e, "parent", link=pre + j["parent"])
        el(e, "child", link=pre + j["child"])
        el(e, "axis", xyz=tuple(j["axis"]))
        el(e, "limit", lower=f"{j['lo']:.6g}", upper=f"{j['hi']:.6g}", effort=f"{j['effort']:.6g}", velocity="8.48")


def add_xela_hand(robot, prefix, tool, alu, dark):
    """The LeapXELA hand (a LEAP Hand carrying XELA uSkin pads: hand_xela.py) on the flange, on an adapter that
    holds it at the angle layout2.palm_in_tool() gives. Joints are named <prefix>h<joint name> (L_hif_mcp ...),
    links <prefix>hand_<link>, and each collision shape <link>_col_<mesh> so that the skins can be told apart."""
    import hand_xela as HX
    h = HX.Hand()
    P = L.palm_in_tool()
    ex, ey, ez = L.HAND_CAM_EYE
    yaw = math.atan2(ey, ex)
    # adapter: a plate under the changer and a strut from it to the middle of the palm's back
    back = (P @ np.array([0.007, 0.0315, 0.080, 1.0]))[:3]              # middle of the palm's flat back, in the tool frame
    top = np.array([0.0, 0.0, CHANGER_H + 0.006])
    d = back - top
    ln = float(np.linalg.norm(d))
    zdir = d / ln
    xdir = np.cross([0.0, 1.0, 0.0], zdir)
    xdir = xdir / np.linalg.norm(xdir) if np.linalg.norm(xdir) > 1e-6 else np.array([1.0, 0.0, 0.0])
    Rs = np.column_stack([xdir, np.cross(zdir, xdir), zdir])
    shapes = [("cyl", (CHANGER_R, CHANGER_H), (0, 0, CHANGER_H / 2), (0, 0, 0), alu),
              ("box", (0.070, 0.070, 0.012), (0, 0, CHANGER_H + 0.006), (0, 0, 0), alu),
              ("box", (0.040, 0.040, ln), tuple((top + back) / 2), rpy_of(Rs), alu),
              ("box", (0.042, 0.042, 0.023), (ex, ey, ez - 0.012), (0, 0, yaw), dark)]                            # camera housing
    cam_top = np.array([ex, ey, ez - 0.024])
    d2 = cam_top - top
    l2 = float(np.linalg.norm(d2))
    z2 = d2 / l2
    x2 = np.cross([0.0, 1.0, 0.0], z2)
    x2 = x2 / np.linalg.norm(x2) if np.linalg.norm(x2) > 1e-6 else np.array([1.0, 0.0, 0.0])
    shapes.append(("box", (0.008, 0.020, l2), tuple((top + cam_top) / 2), rpy_of(np.column_stack([x2, np.cross(z2, x2), z2])), alu))   # camera strut
    link(robot, tool, 0.25, shapes, com=(0, 0, 0.03), size_for_inertia=(0.07, 0.07, 0.06))
    pre = prefix + "hand_"
    for name, l in h.links.items():
        e = el(robot, "link", name=pre + name)
        i = el(e, "inertial")
        el(i, "origin", xyz=tuple(l["com"]), rpy=(0, 0, 0))
        el(i, "mass", value=f"{l['mass']:.6g}")
        ixx, iyy, izz, ixy, ixz, iyz = l["inertia"]
        el(i, "inertia", ixx=f"{ixx:.6g}", ixy=f"{ixy:.6g}", ixz=f"{ixz:.6g}", iyy=f"{iyy:.6g}", iyz=f"{iyz:.6g}", izz=f"{izz:.6g}")
        for k, g in enumerate(l["geoms"]):
            for tag in ("visual", "collision"):
                v = el(e, tag, name=f"{pre}{name}_{'vis' if tag == 'visual' else 'col'}_{k}_{g['mesh']}")
                el(v, "origin", xyz=tuple(g["T"][:3, 3]), rpy=rpy_of(g["T"][:3, :3]))
                el(el(v, "geometry"), "mesh", filename="package://leap_xela/" + g["file"])
                if tag == "visual":
                    skin = g["mesh"].startswith("uspa") or "fingert" in g["mesh"]
                    el(el(v, "material", name=f"{pre}{name}_mat_{k}"), "color", rgba="0.12 0.12 0.13 1" if skin else g["rgba"])
    joint(robot, pre + "mount", "fixed", tool, pre + HX.ROOT, xyz=tuple(P[:3, 3]), rpy=rpy_of(P[:3, :3]))
    for n, j in h.joints.items():
        e = el(robot, "joint", name=f"{prefix}h{n}", type="revolute")
        Tj = j["T"]
        el(e, "origin", xyz=tuple(Tj[:3, 3]), rpy=rpy_of(Tj[:3, :3]))
        el(e, "parent", link=pre + j["parent"])
        el(e, "child", link=pre + j["child"])
        el(e, "axis", xyz=tuple(j["axis"]))
        el(e, "limit", lower=f"{j['lo']:.6g}", upper=f"{j['hi']:.6g}", effort=f"{j['effort']:.6g}", velocity="8.48")


def build(mount):
    robot = ET.Element("robot", name="lab_duo")
    back = L.column_back(mount)
    grey, dark, alu, blue, white = "0.55 0.57 0.60 1", "0.15 0.15 0.17 1", "0.78 0.79 0.81 1", "0.10 0.30 0.75 1", "0.93 0.93 0.95 1"
    span = L.RAIL_X[1] - L.RAIL_X[0] + CARRIAGE[0] + 0.10
    xm = (L.RAIL_X[0] + L.RAIL_X[1]) / 2
    # the robot's root frame is the world frame of layout2.py
    link(robot, "rail", 60.0, [("box", (span, 0.30, 0.06), (xm, L.RAIL_Y - back, 0.03), (0, 0, 0), grey)], size_for_inertia=(span, 0.3, 0.06))
    link(robot, "carriage", 45.0, [("box", CARRIAGE, (0, 0, CARRIAGE[2] / 2), (0, 0, 0), dark),
                                   ("box", (COLUMN[0], COLUMN[1], L.LIFT_Z[0] - 0.22 - CARRIAGE[2]), (0, 0, (L.LIFT_Z[0] - 0.22 + CARRIAGE[2]) / 2), (0, 0, 0), alu)],
         com=(0, 0, 0.2), size_for_inertia=CARRIAGE)
    joint(robot, "rail_x", "prismatic", "rail", "carriage", xyz=(0, L.RAIL_Y - back, 0.06), axis=(1, 0, 0),
          limit=(L.RAIL_X[0], L.RAIL_X[1], 2000, 0.5))
    # lift: inner column + cross beam. Its origin is on the column axis at the height of the arms' mounting faces
    # when lift_z = 0, i.e. LIFT_Z[0] above the floor.
    stroke = L.LIFT_Z[1] - L.LIFT_Z[0]
    inner = (COLUMN[0] - 0.03, COLUMN[1] - 0.03, stroke + 0.25)
    if mount == "side":         # a torso block on top of the column; the arms bolt to its left and right faces
        top = [("box", (2 * L.ARM_DX, 0.18, 0.30), (0, 0, 0.0), (0, 0, 0), white)]
        inner_z = -inner[2] / 2 - 0.15
    else:                       # a cross beam in front of the column; the arms stand on it
        top = [("box", BEAM, (0, 0.14, -BEAM[2] / 2), (0, 0, 0), dark), ("box", (0.10, 0.10, 0.06), (0, 0.06, -0.03), (0, 0, 0), dark)]
        inner_z = -inner[2] / 2 - 0.02
    link(robot, "lift", 18.0, [("box", inner, (0, 0, inner_z), (0, 0, 0), alu)] + top, com=(0, 0.05, -0.2), size_for_inertia=(0.2, 0.2, 0.8))
    joint(robot, "lift_z", "prismatic", "carriage", "lift", xyz=(0, 0, L.LIFT_Z[0] - 0.06), axis=(0, 0, 1), limit=(0.0, stroke, 3000, 0.08))
    lift_origin = np.array([0.0, L.RAIL_Y - back, L.LIFT_Z[0]])
    for side, prefix in ((-1, "L_"), (1, "R_")):
        T = L.arm_base(side, 0.0, L.LIFT_Z[0], mount)
        T[:3, 3] -= lift_origin
        add_arm(robot, prefix, "lift", T)
        # tool changer + tool body on the flange
        tool = prefix + "tool"
        hands = L.has_hand(prefix)
        if hands:
            (add_xela_hand if L.HAND_MODEL == "xela" else add_leap_hand)(robot, prefix, tool, alu, dark)
        elif side > 0:
            shapes = [("cyl", (CHANGER_R, CHANGER_H), (0, 0, CHANGER_H / 2), (0, 0, 0), alu),
                      ("box", GRIPPER, (0, 0, CHANGER_H + GRIPPER[2] / 2), (0, 0, 0), dark)]
            link(robot, tool, 0.75, shapes, com=(0, 0, 0.06), size_for_inertia=(0.05, 0.05, 0.12))
            z0 = CHANGER_H + GRIPPER[2]
            for tag, sgn in (("a", 1.0), ("b", -1.0)):
                f = prefix + "finger_" + tag
                # finger frame: z to the tip, gripping face in its plane y = 0, facing the other finger
                yaw = 0.0 if sgn < 0 else math.pi
                tipz = P.FINGER_LEN - P.FINGER_TIP_LEN
                rl, tt, pw = P.FINGER_RELIEF * MM, P.FINGER_TIP_T * MM, P.FINGER_TIP_W * MM
                z3 = (P.FINGER_LEN - P.FINGER_PAD_H) * MM
                shapes = [("mesh", "package://scene_v2/assets/finger.obj", (0, 0, 0), (0, 0, 0), alu),
                          ("box", (P.FINGER_ROOT_W * MM, P.FINGER_ROOT_T * MM, 0.025), (0, rl + P.FINGER_ROOT_T * MM / 2, 0.0125), (0, 0, 0), alu),
                          ("box", ((P.FINGER_ROOT_W * MM + pw) / 2, (P.FINGER_ROOT_T * MM + tt) / 2, tipz * MM - 0.025),
                           (0, rl + (P.FINGER_ROOT_T * MM + tt) / 4, (0.025 + tipz * MM) / 2), (0, 0, 0), alu),
                          ("box", (pw, tt, z3 - tipz * MM), (0, rl + tt / 2, (z3 + tipz * MM) / 2), (0, 0, 0), alu),
                          ("box", (pw, rl + tt, P.FINGER_PAD_H * MM), (0, (rl + tt) / 2, z3 + P.FINGER_PAD_H * MM / 2), (0, 0, 0), alu)]
                l = link(robot, f, 0.03, shapes[:1], com=(0, 0.003, 0.04), size_for_inertia=(0.018, 0.008, 0.095), collide=False)
                for k, (kind, dims, xyz, rpy, _) in enumerate(shapes[1:]):
                    c = el(l, "collision", name=f"{f}_collision_{k}")
                    el(c, "origin", xyz=xyz, rpy=rpy)
                    el(el(c, "geometry"), "box", size=dims)
                # at joint value 0 the gripping faces are FINGER_STROKE from the centre line; +value closes
                joint(robot, f, "prismatic", tool, f, xyz=(0, -sgn * FINGER_STROKE, z0), rpy=(0, 0, yaw), axis=(0, -1, 0),
                      limit=(0.0, FINGER_STROKE, 60, 0.05))
        else:
            cup_z = L.TOOL_LEN
            shapes = [("cyl", (CHANGER_R, CHANGER_H), (0, 0, CHANGER_H / 2), (0, 0, 0), alu),
                      ("box", (0.05, 0.03, 0.06), (0, 0, CHANGER_H + 0.03), (0, 0, 0), dark),
                      ("cyl", (0.004, cup_z - CHANGER_H - 0.06 - 0.008), (0, 0, (cup_z - 0.008 + CHANGER_H + 0.06) / 2), (0, 0, 0), alu),   # suction stem
                      ("cyl", (0.0045, 0.0065), (0, 0, cup_z - 0.0015 - 0.00325), (0, 0, 0), blue),                                                # suction cup
                      ("box", (0.004, L.HOOK_Y + 0.004, 0.004), (0.006, L.HOOK_Y / 2, L.HOOK_END_Z - L.HOOK_STEM), (0, 0, 0), alu),                     # hook arm
                      ("box", (0.004, 0.004, 0.012), (0.006, 0.0, L.HOOK_END_Z - L.HOOK_STEM - 0.004), (0, 0, 0), alu),                                  # clamp on the suction stem
                      ("box", (0.003, 0.003, L.HOOK_STEM), (0.0, L.HOOK_Y, L.HOOK_END_Z - L.HOOK_STEM / 2), (0, 0, 0), alu),                             # hook stem
                      ("box", (0.004, L.HOOK_LIP[1] - L.HOOK_LIP[0], L.HOOK_LIP[2]),
                       (0.0, L.HOOK_Y + (L.HOOK_LIP[0] + L.HOOK_LIP[1]) / 2, L.HOOK_END_Z - L.HOOK_LIP[2] / 2), (0, 0, 0), alu),                         # hook lip
                      ("box", (0.012, 0.012, 0.09), (-0.016, 0, CHANGER_H + 0.06 + 0.045), (0, 0, 0), white)]                           # press pad
            cap = os.environ.get("LAB_CAP_DRIVER") == "1"
            orange = "0.95 0.50 0.10 1"
            if cap:                                   # cap driver: bracket, motor, spring slide (fixed parts)
                s, m = L.CAP_SOCKET, L.CAP_MOTOR
                z_sock = L.CAP_MOUTH_Z - s["length"]              # top of the socket
                z_slide = z_sock - 0.016                          # shaft between slide and socket
                z_motor = z_slide - 0.018 - m[2]                  # underside of the motor's top face
                shapes += [("box", (0.006, -L.CAP_Y - 0.015 + 0.010, 0.020), (0.0, (L.CAP_Y - 0.010 - 0.015) / 2, CHANGER_H + 0.045), (0, 0, 0), alu),  # arm
                           ("box", (0.006, 0.020, z_motor - CHANGER_H - 0.035), (0.0, L.CAP_Y, (z_motor + CHANGER_H + 0.035) / 2), (0, 0, 0), alu),     # strut
                           ("box", m, (0.0, L.CAP_Y - 0.0075, z_motor + m[2] / 2), (0, 0, 0), dark),                                                     # motor
                           ("box", (0.014, 0.014, 0.018), (0.0, L.CAP_Y, z_slide - 0.009), (0, 0, 0), alu)]                                              # spring slide
            link(robot, tool, 0.45 + (0.06 if cap else 0.0), shapes, com=(0, 0, 0.05), size_for_inertia=(0.05, 0.05, 0.12))
            if cap:                                   # the turning part: shaft and splined socket, unlimited rotation
                sock = prefix + "cap_socket"
                parts = [("cyl", (0.003, 0.016), (0, 0, -s["length"] - 0.008), (0, 0, 0), alu),
                         ("cyl", (s["od"] / 2, s["length"] - s["depth"]), (0, 0, -s["depth"] - (s["length"] - s["depth"]) / 2), (0, 0, 0), orange),
                         ("cyl", (s["od"] / 2, s["depth"]), (0, 0, -s["depth"] / 2), (0, 0, 0), orange)]
                sl = link(robot, sock, 0.012, parts, size_for_inertia=(0.017, 0.017, 0.03), collide=False)
                for k, (_, dims, xyz, rpy, _c) in enumerate(parts[:2]):      # the skirt (last part) is hollow: no solid there
                    c = el(sl, "collision", name=f"{sock}_collision_{k}")
                    el(c, "origin", xyz=xyz, rpy=rpy)
                    el(el(c, "geometry"), "cylinder", radius=f"{dims[0]:.6g}", length=f"{dims[1]:.6g}")
                el(joint(robot, sock, "continuous", tool, sock, xyz=L.CAP_POINT, axis=(0, 0, 1)), "limit", effort="0.5", velocity="6.0")
        if hands:
            joint(robot, prefix + "flange", "fixed", prefix + "wrist3_link", tool, xyz=(0, 0, 0.099))
            continue
        cam = prefix + "camera"                       # the wrist camera's housing (the camera itself is added in the simulator)
        # the housing, and the bracket that carries it: a band clamped round the tool body and an arm out to the housing
        cx = L.CAM_EYE[0] + 0.016                      # housing centre, from the tool axis
        link(robot, cam, 0.09, [("box", (0.023, 0.042, 0.042), (0, 0, 0), (0, 0, 0), dark),
                                ("box", (cx - 0.0115 - 0.025, 0.030, 0.006), (-(cx + 0.0115 + 0.025) / 2 + 0.0115, 0, 0), (0, 0, 0), alu),
                                ("box", (0.058, 0.036, 0.010), (-cx, 0, 0), (0, 0, 0), alu)],
             size_for_inertia=(0.06, 0.042, 0.042))
        joint(robot, cam + "_mount", "fixed", tool, cam, xyz=(L.CAM_EYE[0] + 0.016, L.CAM_EYE[1], L.CAM_EYE[2] - 0.027))
        joint(robot, prefix + "flange", "fixed", prefix + "wrist3_link", tool, xyz=(0, 0, 0.099))
    return robot


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--mount", default=L.DEFAULT_MOUNT)
    ap.add_argument("--out", required=True)
    args = ap.parse_args()
    robot = build(args.mount)
    ET.indent(robot)
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    f = out / "lab_duo.urdf"
    ET.ElementTree(robot).write(f, xml_declaration=True, encoding="utf-8")
    print("wrote", f, "links", len(robot.findall("link")), "joints", len(robot.findall("joint")),
          "moving joints", sum(j.get("type") != "fixed" for j in robot.findall("joint")))


if __name__ == "__main__":
    main()
