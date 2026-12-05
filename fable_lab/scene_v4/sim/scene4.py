"""Scene 4 in the simulator: a desk, scene 3's arm (one Seeed Studio reBot Arm B601-RS with its gripper and wrist
camera), a USB Type-A socket fixed in a small block on the desk with its opening facing sideways, and a USB-A plug
lying on the desk at the end of a short cable (layout4.py).

The socket and the plug are built from plain boxes, so that what collides is exactly what the dimensions say (a
convex hull round a whole plug would fill in the space the socket's tongue has to enter: the fault found on the
gripper's fingers in scene 3).

Importing this module starts the simulator (through scene 3's and scene 2's modules). Call build() once.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V4 = HERE.parent
sys.path.insert(0, str(V4.parent / "scene_v3" / "sim"))
sys.path.insert(0, str(V4))
import scene3 as S3  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402
import layout4 as L4  # noqa: E402

S2, L, L3, K, ls, app, args = S3.S2, S3.L, S3.L3, S3.K, S3.ls, S3.app, S3.args
MM = L4.MM
BLACK, STEEL, IVORY, GREY = (0.05, 0.05, 0.06), (0.75, 0.76, 0.78), (0.93, 0.92, 0.86), (0.22, 0.23, 0.26)
CONTACT_OFFSET = 0.0003       # m: far below the 0.25 mm clearances of the fit
PLUG, SOCKET, CABLE = "/World/USB/Plug", "/World/USB/Socket", "/World/USB/Cable"
_MATS = {}


def _stage():
    import isaacsim.core.experimental.utils.stage as stage_utils
    return stage_utils.get_current_stage()


def _material(name, mu, combine):
    from pxr import PhysxSchema, UsdPhysics, UsdShade
    if name not in _MATS:
        m = UsdShade.Material.Define(_stage(), "/World/USB/Materials/" + name)
        a = UsdPhysics.MaterialAPI.Apply(m.GetPrim())
        a.CreateStaticFrictionAttr(mu)
        a.CreateDynamicFrictionAttr(mu)
        a.CreateRestitutionAttr(0.0)
        PhysxSchema.PhysxMaterialAPI.Apply(m.GetPrim()).CreateFrictionCombineModeAttr(combine)
        _MATS[name] = m
    return _MATS[name]


def _xform(path, T):
    from pxr import Gf, UsdGeom
    x = UsdGeom.Xform.Define(_stage(), path)
    x.ClearXformOpOrder()
    q = ls.matrix_to_quat(T[:3, :3])
    x.AddTranslateOp().Set(Gf.Vec3d(*map(float, T[:3, 3])))
    x.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    return x.GetPrim()


def _solid(path, shape, size, centre, color, material=None, R=np.eye(3)):
    """A box (size = its three edge lengths) or a capsule along x (size = (length between the cap centres, radius)),
    in its parent's frame, metres. material None: looks only, no collision."""
    from pxr import Gf, PhysxSchema, UsdGeom, UsdPhysics, UsdShade
    stage = _stage()
    if shape == "box":
        g = UsdGeom.Cube.Define(stage, path)
        g.CreateSizeAttr(1.0)
        g.CreateExtentAttr([Gf.Vec3f(-0.5, -0.5, -0.5), Gf.Vec3f(0.5, 0.5, 0.5)])
    else:
        g = UsdGeom.Capsule.Define(stage, path)
        g.CreateAxisAttr("X")
        g.CreateHeightAttr(float(size[0]))
        g.CreateRadiusAttr(float(size[1]))
    g.ClearXformOpOrder()
    q = ls.matrix_to_quat(np.asarray(R, float))
    g.AddTranslateOp().Set(Gf.Vec3d(*map(float, centre)))
    g.AddOrientOp().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(*map(float, q[1:]))))
    if shape == "box":
        g.AddScaleOp().Set(Gf.Vec3f(*map(float, size)))
    g.CreateDisplayColorAttr([Gf.Vec3f(*color)])
    if material is not None:
        UsdPhysics.CollisionAPI.Apply(g.GetPrim())
        pc = PhysxSchema.PhysxCollisionAPI.Apply(g.GetPrim())
        pc.CreateContactOffsetAttr(CONTACT_OFFSET)
        pc.CreateRestOffsetAttr(0.0)
        UsdShade.MaterialBindingAPI.Apply(g.GetPrim()).Bind(material, UsdShade.Tokens.weakerThanDescendants, "physics")
    return g


def _between(path, lo, hi, color, material):
    """A box given by two opposite corners, millimetres."""
    lo, hi = np.asarray(lo, float) * MM, np.asarray(hi, float) * MM
    return _solid(path, "box", hi - lo, (lo + hi) / 2, color, material)


def _body(prim, mass, inertia=None):
    from pxr import Gf, PhysxSchema, UsdPhysics
    UsdPhysics.RigidBodyAPI.Apply(prim)
    m = UsdPhysics.MassAPI.Apply(prim)
    m.CreateMassAttr(float(mass))
    if inertia:
        m.CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
    b = PhysxSchema.PhysxRigidBodyAPI.Apply(prim)
    b.CreateSolverPositionIterationCountAttr(32)
    b.CreateSolverVelocityIterationCountAttr(4)
    b.CreateSleepThresholdAttr(0.0)
    b.CreateMaxDepenetrationVelocityAttr(0.5)
    PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)


def add_socket(T):
    """The socket in its block, fixed. T: the socket frame's pose in the world."""
    _xform(SOCKET, T)
    plastic, metal = _material("block", 0.5, "average"), _material("metal", L4.MU_METAL, "min")
    w, h, d = L4.OPEN_W_MM / 2, L4.OPEN_H_MM / 2, L4.OPEN_DEPTH_MM
    bd, bw, bh = L4.BLOCK_MM
    zlo, zhi = -L4.OPEN_CENTRE_H_MM, bh - L4.OPEN_CENTRE_H_MM
    # the block, in four pieces round the opening and one behind it; the opening's walls are these pieces' faces
    _between(SOCKET + "/above", (-bd, -bw / 2, h), (0, bw / 2, zhi), GREY, metal)
    _between(SOCKET + "/below", (-bd, -bw / 2, zlo), (0, bw / 2, -h), GREY, metal)
    _between(SOCKET + "/side_a", (-bd, w, -h), (0, bw / 2, h), GREY, metal)
    _between(SOCKET + "/side_b", (-bd, -bw / 2, -h), (0, -w, h), GREY, metal)
    _between(SOCKET + "/back", (-bd, -w, -h), (-d, w, h), GREY, plastic)
    # the tongue: in the upper half of the opening, where the plug's cavity is
    z0 = (L4.CAVITY_H_MM - L4.TONGUE_T_MM) / 2
    _between(SOCKET + "/tongue", (-d, -L4.TONGUE_W_MM / 2, z0), (-d + L4.TONGUE_LEN_MM, L4.TONGUE_W_MM / 2, z0 + L4.TONGUE_T_MM), IVORY, plastic)
    # lead-in lips round the opening, each hinged on an edge of the opening and leaning outward
    a, n, t = math.radians(L4.FLARE_DEG), L4.FLARE_LEN_MM * MM, 0.0003
    c, s = math.cos(a), math.sin(a)
    for name, sgn in (("lip_top", 1.0), ("lip_bottom", -1.0)):
        R = np.array([[c, 0, -sgn * s], [0, 1, 0], [sgn * s, 0, c]])            # the lip's long edge leans up (down) by FLARE_DEG
        centre = np.array([0, 0, sgn * h * MM]) + R @ np.array([n / 2, 0, sgn * t / 2])
        _solid(SOCKET + "/" + name, "box", (n, 2 * w * MM, t), centre, STEEL, metal, R)
    for name, sgn in (("lip_a", 1.0), ("lip_b", -1.0)):
        R = np.array([[c, -sgn * s, 0], [sgn * s, c, 0], [0, 0, 1]])
        centre = np.array([0, sgn * w * MM, 0]) + R @ np.array([n / 2, sgn * t / 2, 0])
        _solid(SOCKET + "/" + name, "box", (n, t, 2 * h * MM), centre, STEEL, metal, R)
    return SOCKET


def add_plug(T):
    """The plug, a free body, and its cable. T: the plug frame's pose in the world. Returns the plug's path and the
    cable segments' paths."""
    from pxr import Gf, UsdPhysics
    stage = _stage()
    prim = _xform(PLUG, T)
    grip, metal = _material("overmould", L4.MU_OVERMOULD, "max"), _material("metal", L4.MU_METAL, "min")
    ol, ow, oh = L4.OVERMOULD_MM
    W, H, n, t, cav = L4.SHELL_W_MM / 2, L4.SHELL_H_MM / 2, L4.SHELL_LEN_MM, L4.SHELL_WALL_MM, L4.CAVITY_H_MM
    top = H - t                                     # underside of the shell's top wall
    floor = top - cav                               # top of the plug's own plastic: the cavity lies between the two
    _between(PLUG + "/overmould", (-ol, -ow / 2, -oh / 2), (0, ow / 2, oh / 2), BLACK, grip)
    rl, rw, rh = L4.RELIEF_MM
    _between(PLUG + "/relief", (-ol - rl, -rw / 2, -rh / 2), (-ol, rw / 2, rh / 2), BLACK, grip)
    _between(PLUG + "/shell_lower", (0, -W, -H), (n, W, floor), STEEL, metal)          # bottom wall and the plug's plastic, as one
    _between(PLUG + "/shell_top", (0, -W, top), (n, W, H), STEEL, metal)
    _between(PLUG + "/shell_a", (0, W - t, floor), (n, W, top), STEEL, metal)
    _between(PLUG + "/shell_b", (0, -W, floor), (n, -W + t, top), STEEL, metal)
    _between(PLUG + "/plastic_face", (n - 0.2, -W + t, floor - 0.01), (n - 0.1, W - t, floor + 0.02), IVORY, None)   # looks only: the white plastic seen in the tip
    _body(prim, L4.PLUG_MASS)
    segs = []
    if L4.CABLE:
        rubber = _material("cable", L4.MU_CABLE, "average")
        seg, r = L4.CABLE_SEG_MM * MM, L4.CABLE_D_MM / 2 * MM
        prev, at_prev = PLUG, np.array([-(ol + rl) * MM, 0.0, 0.0])       # where the cable leaves the strain relief
        for i in range(L4.CABLE_SEGS):
            Ts = T.copy()
            Ts[:3, 3] = T[:3, 3] + T[:3, :3] @ np.array([-(ol + rl) * MM - (i + 0.5) * seg, 0.0, 0.0])
            path = f"{CABLE}/seg_{i:02d}"
            sp = _xform(path, Ts)
            _solid(path + "/skin", "capsule", (seg - 2 * r, r), (0, 0, 0), GREY, rubber)
            _body(sp, L4.CABLE_KG_PER_M * seg, L4.CABLE_INERTIA)
            j = UsdPhysics.Joint.Define(stage, f"{CABLE}/joint_{i:02d}")
            j.CreateBody0Rel().SetTargets([prev])
            j.CreateBody1Rel().SetTargets([path])
            j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, at_prev)))
            j.CreateLocalPos1Attr(Gf.Vec3f(seg / 2, 0.0, 0.0))
            j.CreateLocalRot0Attr(Gf.Quatf(1.0))
            j.CreateLocalRot1Attr(Gf.Quatf(1.0))
            for ax in ("transX", "transY", "transZ"):                     # held together: no stretch
                lim = UsdPhysics.LimitAPI.Apply(j.GetPrim(), ax)
                lim.CreateLowAttr(1.0)
                lim.CreateHighAttr(-1.0)
            for ax in ("rotX", "rotY", "rotZ"):                           # bends and twists against a weak spring
                d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), ax)
                d.CreateTypeAttr("force")
                d.CreateTargetPositionAttr(0.0)
                d.CreateStiffnessAttr(L4.CABLE_BEND_NM_PER_DEG)
                d.CreateDampingAttr(L4.CABLE_DAMP)
            segs.append(path)
            prev, at_prev = path, np.array([-seg / 2, 0.0, 0.0])
    return PLUG, segs


def build():
    """Desk, arm, cameras, socket, plug and cable. Returns a dict: plug path, cable segment paths, the socket's
    pose, the articulation root, link paths, the wrist camera, its optical frame in the gripper body, the
    third-person camera."""
    from isaacsim.core.experimental.objects import DomeLight
    ls.define_physics_scene(steps_per_second=S2.PHYSICS_HZ, gpu=True)
    ls._box("/World/Floor", (6.0, 6.0, 0.1), (0, 0, -0.05), "gray")
    ls._box("/World/WallN", (6.0, 0.1, 3.0), (0, 2.0, 1.5), "lightgray")
    DomeLight("/World/DomeLight").set_intensities(650)
    ls._box("/World/Bench/Stand", (L.BENCH_LEN, L.BENCH_DEPTH, L.BENCH_TOP - 0.04), (0, L.BENCH_DEPTH / 2, (L.BENCH_TOP - 0.04) / 2), "gray")
    ls._box("/World/Bench/Top", (L.BENCH_LEN, L.BENCH_DEPTH, 0.04), (0, L.BENCH_DEPTH / 2, L.BENCH_TOP - 0.02), "lightgray")
    Ts = L4.socket_pose(L.BENCH_TOP)
    add_socket(Ts)
    Tp = L4.plug_start_pose(L.BENCH_TOP)
    Tp[2, 3] += 0.0005                              # set down from half a millimetre
    plug, segs = add_plug(Tp)
    root, links = S3.add_robot(S2.REPO.parent / "data" / "scene_v4" / "robot")
    wrist, C = S3.add_wrist_camera(links)
    L3.THIRD_EYE, L3.THIRD_LOOK, L3.THIRD_FOCAL_MM = L4.THIRD_EYE, L4.THIRD_LOOK, L4.THIRD_FOCAL_MM
    third = S3.add_third_camera()
    return {"plug": plug, "cable": segs, "socket_pose": Ts, "root": root, "links": links, "wrist": wrist, "C": C, "third": third}
