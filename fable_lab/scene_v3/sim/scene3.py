"""Scene 3 in the simulator: scene 2's bench objects, drawn in around one Seeed Studio reBot Arm B601-RS that is
bolted to the bench top (layout3.py), with the maker's RealSense D405 wrist mount.

Importing this module starts the simulator (through scene 2's module, whose bench-building code is reused as it
is). Call build() once.
"""
from __future__ import annotations

import copy
import math
import sys
import xml.etree.ElementTree as ET
from pathlib import Path

HERE = Path(__file__).resolve().parent
V3 = HERE.parent
sys.path.insert(0, str(V3.parent / "scene_v2" / "sim"))
sys.path.insert(0, str(V3))
sys.path.insert(0, str(V3 / "robot"))
import scene2 as S2  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402
import layout3 as L3  # noqa: E402
import rebot_kin as K  # noqa: E402

L, P, ls, app, args = S2.L, S2.P, S2.ls, S2.app, S2.args
L3.apply(L)                     # scene 2's objects go where this scene has them
ARM_K, ARM_C = 2.0e4, 4.0e2     # joint servo: N m per degree, N m s per degree (stiff, within the motors' torque limits)
FINGER_K, FINGER_C = 2.5e5, 2.0e3
CAMERA_URDF = K.REBOT_DIR / "Camera" / "urdf" / "d405.urdf"
ARM_JOINTS = [f"joint{k}" for k in range(1, 7)]
FINGER_JOINTS = ["gripper_joint1", "gripper_joint2"]


def _fixed(e):
    o = e.find("origin")
    if o is None:
        return np.eye(4)
    return K._fixed([float(v) for v in (o.get("xyz") or "0 0 0").split()], [float(v) for v in (o.get("rpy") or "0 0 0").split()])


def camera_in_gripper():
    """Pose of the D405's colour optical frame (z forward, x right, y down) in the gripper body's frame, from the
    maker's wrist-mount description."""
    r = ET.parse(CAMERA_URDF).getroot()
    J = {j.find("child").get("link"): j for j in r.findall("joint")}
    T, link = np.eye(4), "camera_color_optical_frame"
    while link != "gripper_end":
        T = _fixed(J[link]) @ T
        link = J[link].find("parent").get("link")
    return T


def make_urdf(out_dir):
    """The maker's arm description with absolute mesh paths, standing on a 'bench' link at layout3's place, plus the
    wrist camera's bracket and body (for looks and for collisions; the camera itself is added as a prim)."""
    r = ET.parse(K.URDF).getroot()
    for m in r.iter("mesh"):
        m.set("filename", str((K.URDF.parent / m.get("filename")).resolve()))
    for j in r.findall("joint"):                      # the maker's file gives the two fingers different travels; a
        if j.get("name") in FINGER_JOINTS:            # parallel gripper's fingers travel alike
            j.find("limit").set("upper", f"{L3.FINGER_TRAVEL:.4f}")
            j.find("limit").set("effort", f"{L3.FINGER_FORCE:.1f}")
    # Finger collision shapes. The maker's URDF gives each finger one mesh; the simulator wraps it in a single convex
    # hull, and because a finger is L-shaped (jaw plus carriage) that hull fills the space BETWEEN the jaws: closing
    # them knocked a tube out of its stand before they reached it (keeper's check, 2026-11-14). The maker's own
    # simulator files have the same finger cut into convex pieces for this reason (meshes/mujoco_collision, placed in
    # the gripper body's frame); those are used here.
    pieces = {"gripper_left": ("right_finger_front", "right_finger_mid", "right_finger_rear", "colored_right_finger_carriage_grey", "colored_right_finger_travel_stop_yellow"),
              "gripper_right": ("left_finger_front", "left_finger_mid", "left_finger_rear", "colored_left_finger_carriage_grey", "colored_left_finger_travel_stop_yellow")}
    joint_of = {"gripper_left": "gripper_joint1", "gripper_right": "gripper_joint2"}
    for l in r.findall("link"):
        if l.get("name") in pieces:
            for c in l.findall("collision"):
                l.remove(c)
            Tj = _fixed(next(j for j in r.findall("joint") if j.get("name") == joint_of[l.get("name")]))
            Ti = np.linalg.inv(Tj)
            rpy = S2.make_robot_urdf.rpy_of(Ti[:3, :3])
            for k, name in enumerate(pieces[l.get("name")]):
                c = ET.SubElement(l, "collision", name=f"{l.get('name')}_col_{k}")
                ET.SubElement(c, "origin", xyz=" ".join(f"{v:.8g}" for v in Ti[:3, 3]), rpy=" ".join(f"{v:.8g}" for v in rpy))
                ET.SubElement(ET.SubElement(c, "geometry"), "mesh", filename=str((K.URDF.parent.parent / "meshes" / "mujoco_collision" / (name + ".stl")).resolve()))
    cam = ET.parse(CAMERA_URDF).getroot()
    keep = ("camera_mount_link", "camera_bottom_screw_frame", "camera_link")
    for l in cam.findall("link"):
        if l.get("name") in keep:
            l = copy.deepcopy(l)
            for m in l.iter("mesh"):
                m.set("filename", str((CAMERA_URDF.parent / m.get("filename")).resolve()))
            if l.find("inertial") is None:
                i = ET.SubElement(l, "inertial")
                ET.SubElement(i, "mass", value="0.06" if l.get("name") == "camera_link" else "0.02")
                ET.SubElement(i, "inertia", ixx="1e-5", ixy="0", ixz="0", iyy="1e-5", iyz="0", izz="1e-5")
            r.append(l)
    for j in cam.findall("joint"):
        if j.find("child").get("link") in keep:
            r.append(copy.deepcopy(j))
    B = L3.arm_base(L.BENCH_TOP)
    ET.SubElement(r, "link", name="bench")
    j = ET.SubElement(r, "joint", name="bolted", type="fixed")
    ET.SubElement(j, "origin", xyz=" ".join(f"{v:.6g}" for v in B[:3, 3]), rpy=f"0 0 {L3.ARM_YAW:.6g}")
    ET.SubElement(j, "parent", link="bench")
    ET.SubElement(j, "child", link="base_link")
    out_dir.mkdir(parents=True, exist_ok=True)
    ET.indent(r)
    path = out_dir / "rebot_b601_rs.urdf"
    ET.ElementTree(r).write(path, xml_declaration=True, encoding="utf-8")
    return path


def add_robot(out_dir):
    """Import the arm, give its joints servos, and return the articulation root's path."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import PhysxSchema, Usd, UsdPhysics

    urdf = make_urdf(out_dir)
    enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    usd = URDFImporter(URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out_dir / "usd"), fix_base=True, collision_type="Convex Hull")).import_urdf()
    print("robot converted:", usd, flush=True)
    add_reference_to_stage(usd_path=usd, prim_path="/World/Robot")
    stage = stage_utils.get_current_stage()
    root, links = None, {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if root is None and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = str(prim.GetPath())
        name = prim.GetName()
        if prim.IsA(UsdPhysics.RevoluteJoint) and name in ARM_JOINTS:
            d = UsdPhysics.DriveAPI.Apply(prim, "angular")
            d.CreateStiffnessAttr(ARM_K)
            d.CreateDampingAttr(ARM_C)
            d.CreateMaxForceAttr(float(K.EFFORT[ARM_JOINTS.index(name)]))      # the motors' torque limits (the maker's file)
        if prim.IsA(UsdPhysics.PrismaticJoint) and name in FINGER_JOINTS:
            d = UsdPhysics.DriveAPI.Apply(prim, "linear")
            d.CreateStiffnessAttr(FINGER_K)
            d.CreateDampingAttr(FINGER_C)
            d.CreateMaxForceAttr(L3.FINGER_FORCE)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):          # the arm's own controller carries its weight
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            links[name] = str(prim.GetPath())
    print("articulation root:", root, "links:", sorted(links), flush=True)
    return root, links


def add_wrist_camera(links):
    """The D405's colour camera, fixed to the gripper body where the maker's mount puts it."""
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils

    C = camera_in_gripper()
    R = C[:3, :3] @ np.diag([1.0, -1.0, -1.0])            # optical frame (z forward, y down) -> the simulator's camera (looks along -z, y up)
    path = links["gripper_end"] + "/wrist_cam"
    cam = UsdGeom.Camera.Define(stage_utils.get_current_stage(), path)
    cam.CreateFocalLengthAttr(float(20.955 / 2 / math.tan(math.radians(L3.WRIST_HFOV_DEG / 2))))
    cam.CreateClippingRangeAttr(Gf.Vec2f(0.005, 1000.0))
    q = ls.matrix_to_quat(R)
    xf = UsdGeom.Xformable(cam)
    xf.ClearXformOpOrder()
    xf.AddTranslateOp().Set(Gf.Vec3d(*map(float, C[:3, 3])))
    xf.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    c = Camera(path, resolution=L3.WRIST_RES)
    c.initialize()
    return c, C


def add_third_camera():
    import omni.replicator.core as rep
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils

    rep.create.camera(position=tuple(L3.THIRD_EYE), look_at=tuple(L3.THIRD_LOOK), name="third", focal_length=L3.THIRD_FOCAL_MM)
    path = "/Replicator/third_Xform/third"
    UsdGeom.Camera(stage_utils.get_current_stage().GetPrimAtPath(path)).GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
    c = Camera(path, resolution=L3.WRIST_RES)
    c.initialize()
    return c


def build(task="load"):
    """Bench, arm and cameras. Returns (free tubes as scene 2 gives them, articulation root, link paths, wrist
    camera, pose of its optical frame in the gripper body's frame, third-person camera)."""
    free = S2.build_bench(task)
    root, links = add_robot(S2.REPO.parent / "data" / "scene_v3" / "robot")
    wrist, C = add_wrist_camera(links)
    third = add_third_camera()
    return free, root, links, wrist, C, third
