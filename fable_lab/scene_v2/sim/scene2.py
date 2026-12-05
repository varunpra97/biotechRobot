"""Scene 2 in the simulator: bench, deep lidded centrifuge with its 24-place rotor, dense rack of snap-cap tubes,
and the two-arm robot (rail, lifting column, two Fairino FR5, tube gripper and lid tool).

This is a separate scene. The existing scene (simulation/sim/lab_scene.py) is not changed; its helper functions for
meshes, colliders and rigid bodies are reused from here.

Usage (.venv-isaac, from the repo root):
    ..\\.venv-isaac\\Scripts\\python.exe fable_lab\\scene_v2\\sim\\scene2.py --out ..\\data\\scene_v2\\shots [--mount upright] [--X -0.55] [--Z 1.15]

What it does: builds the scene, puts both arms on one rotor position (gripper on the tube's body side, lid tool on
its lid) if the reach check finds joint angles for it, lets three free tubes settle (rack, rotor, work stand),
prints where they came to rest, and saves pictures.
"""
from __future__ import annotations

import argparse
import os
import json
import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
V2 = HERE.parent
REPO = V2.parents[1]
sys.path.insert(0, str(REPO / "simulation" / "sim"))
sys.path.insert(0, str(V2))
sys.path.insert(0, str(V2 / "robot"))

ap = argparse.ArgumentParser()
ap.add_argument("--out", required=True)
ap.add_argument("--mount", default="side")
ap.add_argument("--X", type=float, default=-0.55)
ap.add_argument("--Z", type=float, default=1.15)
ap.add_argument("--bore", type=int, default=None, help="rotor position to show both arms at (default: first reachable)")
ap.add_argument("--settle", type=float, default=2.0, help="seconds of physics before the pictures")
args, _ = ap.parse_known_args()

from isaacsim import SimulationApp  # noqa: E402

app = SimulationApp({"headless": True})

import numpy as np  # noqa: E402
import lab_scene as ls  # noqa: E402
import layout2 as L  # noqa: E402
from layout2 import P  # noqa: E402
import fr5_kin as K  # noqa: E402
import reach_check as RC  # noqa: E402
import make_robot_urdf  # noqa: E402

A = V2 / "assets"
RC.COLUMN_BACK = L.column_back(args.mount)
MM = 0.001
PHYSICS_HZ = 240
TUBE_MASS, LID_MASS = 0.0008, 0.0003
FINGER_FORCE = 6.0          # N per finger (limit)
FINGER_STIFFNESS, FINGER_DAMPING = 3e3, 1e2      # N/m, N s/m of each finger's position drive
# The lid's snap. A real snap cap holds until the tab is lifted with 18-33 N (published), then lets go. Modelled
# as a stiff spring toward closed that is switched off once the lid has been forced open by LATCH_DEG:
# release torque = LATCH_NM_PER_DEG * LATCH_DEG = 0.40 N m, i.e. about 21 N at the tab, 19 mm from the hinge.
LATCH_DEG = 4.0
LATCH_NM_PER_DEG = 0.10
HINGE_REST_DEG = 115.0      # where the unsnapped lid comes to rest
RELATCH_DEG = 1.5           # an open lid pushed down to this angle snaps shut again
HINGE_NM_PER_DEG = 3e-6
SCREWS = []                 # one entry per screw-cap tube: {"tube", "cap", "joint", "drive", "angle", "last", "tight", "on"}
CAP_H, CAP_D = 0.008, 0.013
THREAD_TURNS = 1.25         # turns from tight to free
THREAD_BREAK_NM = 0.12      # torque to break a hand-tight cap loose. Thermo Fisher gives 0.014-0.28 N m for capping its 2 mL
                            # screw-cap micro tubes by hand and 0.15-0.28 by machine; 0.12 is a firmly hand-tightened cap [estimated]
THREAD_INERTIA = 1e-5       # kg m2: turning inertia given to a screw-cap tube and its cap (see screw_tube)
THREAD_K_CAL = 1.66         # The spring's number is set this much above THREAD_BREAK_NM / THREAD_BREAK_DEG so that the torque the
                            # FINGERS must put on the cap comes out right. Measured 2026-11-11 with the cap held firmly and twisted
                            # in small steps, everything at rest: the fingers' contact forces (themselves checked against a 50 g
                            # block held in the air: 0.489 N read, 0.4905 N true) gave 13.3 mN m per degree where the number asked
                            # for 22.1. (A torque put on the cap through the simulator's force attribute disagrees with this by a
                            # factor of 1.8, see thread_test.py; the contact forces are the ones that were checked.)
THREAD_BREAK_DEG = 5.0      # it gives this much before it lets go
THREAD_RUN_NM = 0.03        # torque to keep a loosened cap turning: a quarter of the breaking torque             [estimated]
HAND_STIFFNESS, HAND_DAMPING = 0.6, 0.02      # N m per degree, N m s per degree: a stiff position servo within its torque limit
FINGERTIP_FRICTION = 1.0    # the LEAP Hand's fingertips are rubber-like pads                           [estimated]
HAND_PARTS = {}             # prim path of every hand part -> its name ("R_hand_fingertip", ...)
HINGES = []                 # one entry per free tube: {"tube", "lid", "drive", "latched"}
STAND_SEAT = np.zeros(3)
PIP = {"tips": {}, "containers": [], "pipette": None}      # filled by build_bench: what the pipette can pick up and draw from
REAGENT_UL = 1000.0
WHITE, DARK, STEEL, BLUE, TUBE_C, LID_C = (0.92, 0.93, 0.94), (0.15, 0.15, 0.17), (0.62, 0.64, 0.67), (0.10, 0.30, 0.75), (0.80, 0.86, 0.95), (0.97, 0.97, 0.99)


def rot_z(deg):
    a = math.radians(deg)
    return np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])


def place(path, obj, pos, R=np.eye(3), color=WHITE, collision="none", collision_obj=None, material="plastic"):
    """Load a part at a full pose (lab_scene.load_mesh_prim only takes Euler angles)."""
    ls.load_mesh_prim(path, str(A / obj), (0, 0, 0), color=color, material=material, collision=collision is not None,
                      approximation=collision or "none", collision_obj=str(A / collision_obj) if collision_obj else None)
    ls.set_prim_world_pose(path, pos, ls.matrix_to_quat(R))
    return path


def tube(path, pos, R, free=False, lid_open_deg=0.0):
    """A tube and its lid. free: both are dynamic bodies joined by a hinge; otherwise static."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdPhysics

    place(path, "tube.obj", pos, R, TUBE_C, "convexHull", "tube_collision.obj")
    hinge = np.array([-P.LID_HINGE_X, 0.0, P.TUBE_LENGTH]) * MM
    a = math.radians(-lid_open_deg)
    Ry = np.array([[math.cos(a), 0, math.sin(a)], [0, 1, 0], [-math.sin(a), 0, math.cos(a)]])
    place(path + "_lid", "tube_lid.obj", pos + R @ (hinge - Ry @ hinge), R @ Ry, LID_C, "convexHull", "tube_lid_collision.obj")
    if free:
        ls.make_rigid_body(path, TUBE_MASS, kinematic=False)
        ls.make_rigid_body(path + "_lid", LID_MASS, kinematic=False)
        stage = stage_utils.get_current_stage()
        j = UsdPhysics.RevoluteJoint.Define(stage, path + "_hinge")
        j.CreateBody0Rel().SetTargets([path])
        j.CreateBody1Rel().SetTargets([path + "_lid"])
        j.CreateAxisAttr("Y")
        j.CreateLocalPos0Attr(Gf.Vec3f(*hinge))
        j.CreateLocalPos1Attr(Gf.Vec3f(*hinge))
        j.CreateLocalRot0Attr(Gf.Quatf(1.0))
        j.CreateLocalRot1Attr(Gf.Quatf(1.0))
        j.CreateLowerLimitAttr(-120.0)
        j.CreateUpperLimitAttr(0.0)
        d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")      # the snap: see LATCH_DEG above
        d.CreateTargetPositionAttr(0.0)
        d.CreateStiffnessAttr(LATCH_NM_PER_DEG)
        d.CreateDampingAttr(LATCH_NM_PER_DEG * 0.02)
        HINGES.append({"tube": path, "lid": path + "_lid", "drive": d, "latched": True})
        if lid_open_deg > 30.0:           # starts open: unsnapped, held open by the hinge
            HINGES[-1]["latched"] = False
            d.GetTargetPositionAttr().Set(-HINGE_REST_DEG)
            d.GetStiffnessAttr().Set(HINGE_NM_PER_DEG)
            d.GetDampingAttr().Set(HINGE_NM_PER_DEG * 0.04)
    return path


def screw_tube(path, pos, R):
    """A free tube with a SCREW cap. The thread is a turning joint between tube and cap: tight until it is forced
    THREAD_BREAK_DEG (which takes THREAD_BREAK_NM), then turning with a little friction, and free of the tube after
    THREAD_TURNS turns counter-clockwise seen from above. The cap does not rise as it turns (a real one rises about
    2 mm, which the driver's spring slide takes up)."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, UsdPhysics

    place(path, "tube.obj", pos, R, TUBE_C, "convexHull", "tube_collision.obj")
    cap = path + "_cap"
    place(cap, "screw_cap.obj", pos + R @ np.array([0, 0, P.TUBE_LENGTH * MM]), R, (0.95, 0.50, 0.10), "convexHull", "screw_cap.obj")
    # a dark index mark, as moulded or drawn on many caps: a bar from the middle of the top to the edge and down the side
    ls.load_mesh_prim(cap + "/mark", str(A / "screw_cap_mark.obj"), (0, 0, 0), color=(0.05, 0.05, 0.06), material="plastic", collision=False)
    ls.make_rigid_body(path, TUBE_MASS, kinematic=False)
    ls.make_rigid_body(cap, 0.0006, kinematic=False)
    # Turning inertia of the tube and of the cap: THREAD_INERTIA, far more than the real parts have (about 1e-8 kg m2).
    # With the real value the simulator cannot pass the thread's torque through such light bodies: a known torque on
    # the cap did not turn it against the spring at all, and fingers turned the cap while putting under 1 mN m on it
    # (thread_test.py, and the contact record of a turn, 2026-11-11). The masses, and so the weights, are unchanged;
    # the only cost is that these two parts are slow to start spinning or tumbling when thrown.
    for body in (path, cap):
        UsdPhysics.MassAPI.Apply(stage_utils.get_current_stage().GetPrimAtPath(body)).CreateDiagonalInertiaAttr(Gf.Vec3f(THREAD_INERTIA, THREAD_INERTIA, THREAD_INERTIA))
    j = UsdPhysics.RevoluteJoint.Define(stage_utils.get_current_stage(), path + "_thread")
    j.CreateBody0Rel().SetTargets([path])
    j.CreateBody1Rel().SetTargets([cap])
    j.CreateAxisAttr("Z")
    j.CreateLocalPos0Attr(Gf.Vec3f(0.0, 0.0, P.TUBE_LENGTH * MM))
    j.CreateLocalPos1Attr(Gf.Vec3f(0.0, 0.0, 0.0))
    j.CreateLocalRot0Attr(Gf.Quatf(1.0))
    j.CreateLocalRot1Attr(Gf.Quatf(1.0))
    j.CreateJointEnabledAttr(True)
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), "angular")
    d.CreateTargetPositionAttr(0.0)
    d.CreateStiffnessAttr(THREAD_BREAK_NM / THREAD_BREAK_DEG * THREAD_K_CAL)
    d.CreateDampingAttr(THREAD_BREAK_NM / THREAD_BREAK_DEG * 0.02)
    SCREWS.append({"tube": path, "cap": cap, "joint": j, "drive": d, "angle": 0.0, "last": 0.0, "tight": True, "on": True,
                   "zero": 0.0, "zero_set": 0.0})
    return path


def update_threads():
    """Call once per simulator update: the thread's friction. The joint between tube and cap is a stiff spring about
    the tube's axis. Its zero is where the cap 'sticks'. When the cap has been forced further from that zero than the
    spring's give at the breaking torque (tight cap) or at the running torque (loosened cap), the zero slips along
    behind it: that is friction of that size, and a cap that is let go stays where it is. (Leaving the joint free
    with a damper did not work: a loosened cap kept spinning at a steady rate after the fingers let go.)
    Returns what changed now."""
    from pxr import Gf
    out = []
    for s in SCREWS:
        if not s["on"]:
            continue
        Rt = ls.quat_to_matrix(ls.get_prim_world_pose(s["tube"])[3:7])
        Rc = ls.quat_to_matrix(ls.get_prim_world_pose(s["cap"])[3:7])
        Rr = Rt.T @ Rc
        yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
        s["angle"] += (yaw - s["last"] + 180.0) % 360.0 - 180.0
        s["last"] = yaw
        give = THREAD_BREAK_DEG if s["tight"] else THREAD_BREAK_DEG * THREAD_RUN_NM / THREAD_BREAK_NM
        err = s["angle"] - s["zero"]
        if err > give:                               # forced counter-clockwise: the thread slips, the cap unscrews
            s["zero"] = s["angle"] - give
            if s["tight"]:
                s["tight"] = False
                out.append({"event": "cap_broke_loose", "tube": s["tube"]})
        elif err < -give and s["zero"] > 0.0:        # forced clockwise: it screws back on, down to fully home and no further
            s["zero"] = max(0.0, s["angle"] + give)
            if s["zero"] <= 0.0 and not s["tight"]:
                s["tight"] = True
                out.append({"event": "cap_tightened", "tube": s["tube"]})
        if abs(s["zero"] - s["zero_set"]) > 0.05:    # move the joint's zero on the tube's side
            a = math.radians(s["zero"]) / 2.0
            s["joint"].GetLocalRot0Attr().Set(Gf.Quatf(float(math.cos(a)), 0.0, 0.0, float(math.sin(a))))
            s["zero_set"] = s["zero"]
        if s["zero"] >= THREAD_TURNS * 360.0:
            s["on"] = False
            s["joint"].GetJointEnabledAttr().Set(False)
            out.append({"event": "cap_off_thread", "tube": s["tube"]})
    return out


def lid_open_deg(h):
    """How far a free tube's lid is open (degrees), from the two bodies' poses."""
    Rt = ls.quat_to_matrix(ls.get_prim_world_pose(h["tube"])[3:7])
    Rl = ls.quat_to_matrix(ls.get_prim_world_pose(h["lid"])[3:7])
    Rr = Rt.T @ Rl
    return -math.degrees(math.atan2(Rr[0, 2], Rr[0, 0]))


def update_latches():
    """Call once per simulator update: lets go of a lid that has been forced past the snap. Returns the tubes released now."""
    out = []
    for h in HINGES:
        if h["latched"] and lid_open_deg(h) > LATCH_DEG:
            h["latched"] = False
            # once unsnapped, the plastic hinge holds the lid open (a real snap cap springs up and stays up):
            # a weak spring toward HINGE_REST_DEG, about ten times the lid's own weight torque
            h["drive"].GetTargetPositionAttr().Set(-HINGE_REST_DEG)
            h["drive"].GetStiffnessAttr().Set(HINGE_NM_PER_DEG)
            h["drive"].GetDampingAttr().Set(HINGE_NM_PER_DEG * 0.04)
            out.append(h["tube"])
        elif not h["latched"] and lid_open_deg(h) < RELATCH_DEG:
            # pressed shut: the snap takes hold again
            h["latched"] = True
            h["drive"].GetTargetPositionAttr().Set(0.0)
            h["drive"].GetStiffnessAttr().Set(LATCH_NM_PER_DEG)
            h["drive"].GetDampingAttr().Set(LATCH_NM_PER_DEG * 0.02)
            out.append(h["tube"])
    return out


def build_bench(task="load"):
    ls.define_physics_scene(steps_per_second=PHYSICS_HZ, gpu=True)
    from isaacsim.core.experimental.objects import DomeLight
    ls._box("/World/Floor", (6.0, 6.0, 0.1), (0, 0, -0.05), "gray")
    ls._box("/World/WallN", (6.0, 0.1, 3.0), (0, 2.0, 1.5), "lightgray")
    DomeLight("/World/DomeLight").set_intensities(650)
    ls._box("/World/Bench/Stand", (L.BENCH_LEN, L.BENCH_DEPTH, L.BENCH_TOP - 0.04), (0, L.BENCH_DEPTH / 2, (L.BENCH_TOP - 0.04) / 2), "gray")
    ls._box("/World/Bench/Top", (L.BENCH_LEN, L.BENCH_DEPTH, 0.04), (0, L.BENCH_DEPTH / 2, L.BENCH_TOP - 0.02), "lightgray")

    # centrifuge
    place("/World/Centrifuge/Housing", "cf_housing.obj", L.CF_ORIGIN, color=WHITE)
    place("/World/Centrifuge/Bowl", "cf_bowl.obj", L.CF_ORIGIN, color=DARK)
    place("/World/Centrifuge/Knobs", "cf_knobs.obj", L.CF_ORIGIN, color=BLUE, collision=None)
    hinge = np.array([0.0, P.CF_HINGE_Y, P.CF_DECK_H]) * MM
    a = math.radians(-P.CF_LID_OPEN_DEG)
    Rx = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    place("/World/Centrifuge/Lid", "cf_lid.obj", L.CF_ORIGIN + hinge - Rx @ hinge, Rx, WHITE)
    place("/World/Centrifuge/Rotor", "cf_rotor.obj", L.ROTOR_ORIGIN, rot_z(L.ROTOR_YAW_DEG), STEEL, material="metal")

    # rack, full except three places; one free tube stands 3 mm above its seat in place (0, 0)
    place("/World/Rack", "rack.obj", L.RACK_ORIGIN, color=WHITE)
    free = {}
    for r in range(P.RACK_N):
        for c in range(P.RACK_N):
            if (r, c) in ((0, 1), (3, 4), (9, 9)):
                continue
            top = L.rack_slot(r, c)
            is_free = (r, c) == (0, 0)
            pos = top - np.array([0, 0, P.TUBE_LENGTH * MM]) + (np.array([0, 0, 0.003]) if is_free else 0.0)
            p = tube(f"/World/Tubes/rack_{r}_{c}", pos, rot_z(45.0), free=is_free)
            if is_free:
                free["rack 0,0"] = (p, top - np.array([0, 0, P.TUBE_LENGTH * MM]))
    # work stand with one free tube in nest 0
    place("/World/Stand", "stand.obj", L.STAND_ORIGIN, color=STEEL)
    top = L.stand_nest(0)
    seat = top - np.array([0, 0, P.TUBE_LENGTH * MM])
    STAND_SEAT[:] = seat
    if task != "unload":            # for "unload" this nest is empty: the tube taken from the rotor goes here
        if task == "uncap":
            free["stand 0"] = (screw_tube("/World/Tubes/stand_0", seat + np.array([0, 0, 0.002]), rot_z(90.0)), seat)
        else:
            free["stand 0"] = (tube("/World/Tubes/stand_0", seat + np.array([0, 0, 0.002]), rot_z(90.0), free=True,
                                    lid_open_deg=HINGE_REST_DEG if task in ("close", "pipette") else 0.0), seat)
    # reagent: an open tube with liquid in the stand's second nest (fixed in place)
    import liquids
    prof = liquids.Profile(L.tube_inner_profile())
    rtop = L.stand_nest(1)
    rpath = tube("/World/Tubes/reagent", rtop - np.array([0, 0, P.TUBE_LENGTH * MM]), rot_z(90.0), free=False, lid_open_deg=110.0)
    PIP["containers"].clear()
    PIP["containers"].append({"name": "reagent tube", "path": rpath, "profile": prof,
                              "liquid": liquids.LiquidBody(rpath, prof, REAGENT_UL, (0.15, 0.35, 0.90))})
    if "stand 0" in free:
        PIP["containers"].append({"name": "sample tube", "path": free["stand 0"][0], "profile": prof,
                                  "liquid": liquids.LiquidBody(free["stand 0"][0], prof, 0.0, (0.15, 0.35, 0.90))})
    if task in ("experiment", "hand_move"):        # a second stand behind the first, with an open empty tube to collect into (fixed in place)
        o2 = L.STAND_ORIGIN + np.array([0.0, 0.11, 0.0])
        place("/World/Stand2", "stand.obj", o2, color=STEEL)
        ctop = L.stand_nest(0) + np.array([0.0, 0.11, 0.0])
        cpath = tube("/World/Tubes/collection", ctop - np.array([0, 0, P.TUBE_LENGTH * MM]), rot_z(90.0), free=False, lid_open_deg=110.0)
        PIP["containers"].append({"name": "collection tube", "path": cpath, "profile": prof,
                                  "liquid": liquids.LiquidBody(cpath, prof, 0.0, (0.15, 0.35, 0.90))})
    # the pipette, hanging by its flange in a forked stand
    sx, sy = L.PIP_STAND_XY
    hang = np.array(L.PIP_HANG)
    fork_z = hang[2] + L.PIPETTE["body_top"]
    ls._box("/World/PipStand/Base", (0.12, 0.12, 0.01), (sx, sy, L.BENCH_TOP + 0.005), "gray")
    ls._box("/World/PipStand/Post", (0.02, 0.02, fork_z - L.BENCH_TOP), (sx, sy, (fork_z + L.BENCH_TOP) / 2), "gray")
    for k, dx in enumerate((-0.0145, 0.0145)):
        ls._box(f"/World/PipStand/Prong{k}", (0.008, 0.10, 0.006), (sx + dx, sy - 0.05, fork_z - 0.003), "gray")
    ls.load_mesh_prim("/World/Pipette", str(A / "pipette.obj"), tuple(hang + (0, 0, 0.001)), color=(0.80, 0.82, 0.85), material="plastic",
                      approximation="convexHull", collision_obj=str(A / "pipette_collision.obj"))
    ls.make_rigid_body("/World/Pipette", L.PIPETTE["mass"], kinematic=False)
    PIP["pipette"] = "/World/Pipette"
    # pipette tips (row A of the existing bench's tip rack) and the waste bin
    ls.load_mesh_prim("/World/TipRack", ls.TIP_RACK_OBJ, (*L.TIP_RACK_XY, L.BENCH_TOP), color=(0.25, 0.45, 0.8), material="plastic", approximation="none")
    ls.load_mesh_prim("/World/WasteBin", ls.WASTE_BIN_OBJ, (*L.WASTE_BIN_XY, L.BENCH_TOP), color=(0.5, 0.52, 0.55), material="plastic", approximation="none")
    PIP["tips"].clear()
    for k in range(L.N_TIPS):
        top = L.tip_slot(k)
        path = f"/World/Tips/tip_A{k + 1}"
        ls.load_mesh_prim(path, ls.TIP_OBJ, tuple(top - np.array([0, 0, L.TIP_LENGTH])), color=(0.93, 0.93, 0.9), material="plastic",
                          approximation="convexHull", collision_obj=ls.TIP_COLLISION_OBJ)
        ls.make_rigid_body(path, 0.001, kinematic=True, report_contacts=False)
        PIP["tips"][f"A{k + 1}"] = path
    # rotor: static tubes in a few bores, one free tube 3 mm out of its seat
    for i in (3, 4, 9, 15, 16, 21):
        e, ax, xr = L.rotor_bore(i)
        R = np.stack([xr, np.cross(ax, xr), ax], axis=1)
        seat = e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM
        is_free = (i == 15 and task not in ("experiment", "uncap", "hand_move")) or task == "unload"
        p = tube(f"/World/Tubes/rotor_{i}", seat + (0.003 * ax if is_free else 0.0), R, free=is_free)
        if is_free:
            free[f"bore {i}"] = (p, seat)
    return free


def add_robot(out_dir):
    """Write the robot's URDF, convert it, reference it into the stage, give every joint a position drive."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import Usd, UsdPhysics
    import xml.etree.ElementTree as ET

    out_dir.mkdir(parents=True, exist_ok=True)
    robot = make_robot_urdf.build(args.mount)
    ET.indent(robot)
    urdf = out_dir / "lab_duo.urdf"
    ET.ElementTree(robot).write(urdf, xml_declaration=True, encoding="utf-8")
    enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    cfg = URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out_dir / "usd"), fix_base=True, collision_type="Convex Hull",
                             ros_package_paths=[{"name": "fairino_description", "path": str(make_robot_urdf.FR5_DIR)},
                                                {"name": "scene_v2", "path": str(V2)},
                                                {"name": "leap_hand", "path": str(V2.parents[2] / "cad_source" / "leap_hand" / "LEAP_Hand_Sim" / "assets" / "leap_hand")},
                                                {"name": "leap_xela", "path": str(V2.parents[2] / "cad_source" / "leap_xela" / "leapXela-in-hand-manipulation" / "LeapXELA_Hardware_ws" / "leapXela_with_4_4_markers" / "assets")}])
    usd = URDFImporter(cfg).import_urdf()
    print("robot converted:", usd, flush=True)
    add_reference_to_stage(usd_path=usd, prim_path="/World/Robot")
    stage = stage_utils.get_current_stage()
    root, n = None, 0
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if root is None and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = str(prim.GetPath())
        kind = "angular" if prim.IsA(UsdPhysics.RevoluteJoint) else "linear" if prim.IsA(UsdPhysics.PrismaticJoint) else None
        if kind:
            name = prim.GetName()
            hand_joint = len(name) > 3 and name[1:3] == "_h" and (name[3:].isdigit() or name[3:6] in ("if_", "mf_", "rf_", "th_"))   # a hand joint: R_h0 .. L_h15, or L_hif_mcp ...
            k, c = (HAND_STIFFNESS, HAND_DAMPING) if hand_joint else ((2e5, 2e4) if name in ("rail_x", "lift_z") else (FINGER_STIFFNESS, FINGER_DAMPING) if "finger" in name else (2e4, 2e3) if kind == "angular" else (1e4, 1e3))
            d = UsdPhysics.DriveAPI.Apply(prim, kind)
            d.CreateStiffnessAttr(float(k))
            d.CreateDampingAttr(float(c))
            if "finger" in name:
                d.CreateMaxForceAttr(FINGER_FORCE)
            if hand_joint:                        # one small servo per joint: 0.95 N m at most (the hand's own figure)
                d.CreateMaxForceAttr(0.95)
            if "cap_socket" in name:              # the cap driver's motor: 0.5 N m at most
                d.CreateMaxForceAttr(0.5)
            n += 1
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):          # the arm's own controller carries its weight
            from pxr import PhysxSchema
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            if "hand_" in prim.GetName():                 # touch sensing: every part of a hand reports its contacts
                PhysxSchema.PhysxContactReportAPI.Apply(prim).CreateThresholdAttr(0.0)
                HAND_PARTS[str(prim.GetPath())] = prim.GetName()
    if HAND_PARTS:              # rubber fingertips: friction 1.0 (everything else in the scene has the simulator's 0.5)
        from pxr import UsdShade
        mpath = "/World/Materials/FingertipRubber"
        UsdShade.Material.Define(stage, mpath)
        pm = UsdPhysics.MaterialAPI.Apply(stage.GetPrimAtPath(mpath))
        pm.CreateStaticFrictionAttr(FINGERTIP_FRICTION)
        pm.CreateDynamicFrictionAttr(FINGERTIP_FRICTION)
        pm.CreateRestitutionAttr(0.0)
        if L.HAND_MODEL == "xela":      # a soft skin's grip is the pair's friction whatever it touches (the simulator would otherwise
            from pxr import PhysxSchema as _PS      # average it with the other surface's 0.5)
            _PS.PhysxMaterialAPI.Apply(stage.GetPrimAtPath(mpath)).CreateFrictionCombineModeAttr("max")
        # The importer keeps each collision mesh inside an instance, where nothing can be bound to it: until 2026-11-11
        # this loop found no collision prim there and the fingertips silently kept the simulator's 0.5. Un-instance
        # the hand's collision shapes first.
        for path, name in HAND_PARTS.items():
            for pr in Usd.PrimRange(stage.GetPrimAtPath(path)):
                if pr.IsInstanceable() and ("_col_" in pr.GetName() or "_collision" in pr.GetName()):
                    pr.SetInstanceable(False)
        n_bound = 0
        for path, name in HAND_PARTS.items():
            for pr in Usd.PrimRange(stage.GetPrimAtPath(path)):
                # the plain LEAP Hand's fingertips; on the LeapXELA hand every part that carries a skin (fingertips and pads)
                if "fingertip" in name or any(k in str(pr.GetPath()) for k in ("uspa", "fingertop", "thfingertip")):
                    if pr.HasAPI(UsdPhysics.CollisionAPI):
                        UsdShade.MaterialBindingAPI.Apply(pr).Bind(UsdShade.Material(stage.GetPrimAtPath(mpath)), UsdShade.Tokens.weakerThanDescendants, "physics")
                        n_bound += 1
        print("skin friction", FINGERTIP_FRICTION, "bound to", n_bound, "collision shapes of the hand", flush=True)
    print("articulation root:", root, "driven joints:", n, flush=True)
    return root


def add_wrist_cameras():
    """One camera fixed to each arm's tool (layout2.CAM_*). Returns {"L": Camera, "R": Camera}."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Usd

    stage = stage_utils.get_current_stage()
    cams = {}
    for prim in Usd.PrimRange(stage.GetPrimAtPath("/World/Robot")):
        if prim.GetName() in ("L_tool", "R_tool"):
            if L.has_hand(prim.GetName()):
                path, cam = ls.add_hand_camera(str(prim.GetPath()) + "/wrist_cam", L.HAND_CAM_EYE, (0.0, 0.0, L.HAND_TOOL_LEN), L.CAM_FOCAL_MM,
                                               resolution=L.CAM_RES, right=L.HAND_CAM_RIGHT)
            else:
                path, cam = ls.add_hand_camera(str(prim.GetPath()) + "/wrist_cam", L.CAM_EYE, L.CAM_TARGET, L.CAM_FOCAL_MM,
                                               resolution=L.CAM_RES, right=L.CAM_RIGHT)
            cams[prim.GetName()[0]] = cam
    if len(cams) != 2:
        raise RuntimeError(f"wrist cameras: found tool links {sorted(cams)}")
    return cams


def add_pipette(names):
    """The pipette model on the left arm's tool (after add_robot). Tips are made not to collide with the tool, the
    tubes or the stand: see pipette2.py."""
    import isaacsim.core.experimental.utils.stage as stage_utils
    import liquids
    import pipette2
    from pxr import Usd

    stage = stage_utils.get_current_stage()
    others = [PIP["pipette"], "/World/Stand", "/World/TipRack"] + [c["path"] for c in PIP["containers"]] + [h["lid"] for h in HINGES]
    for path in PIP["tips"].values():
        ls.set_collision_filter(path, others)
    pip = pipette2.Pipette2(ls, L, PIP["pipette"], PIP["tips"], PIP["containers"])
    pip.tip_profile = liquids.TIP
    return pip


def both_arms_at_bore():
    """Joint angles putting the gripper on a rotor tube's body side and the lid tool on its lid, or None."""
    rng = np.random.default_rng(0)
    tg = RC.targets("centrifuge", 1)
    order = [args.bore] if args.bore is not None else list(range(P.ROTOR_N))
    for i in order:
        alts = tg[f"bore {i}"]
        for grip_side, lid_side in ((1, -1), (-1, 1)):
            q = {}
            for side, tool in ((grip_side, "grip"), (lid_side, "lid")):
                base = L.arm_base(side, args.X, args.Z, args.mount)
                for poses in alts[tool]:
                    s, _ = RC.reachable(poses[-1] if tool == "grip" else poses[0], base, args.X, args.Z, rng)
                    if s is not None:
                        q[side] = s
                        break
            if len(q) == 2:
                return i, grip_side, q
    return None


def main():
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils
    from PIL import Image

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    free = build_bench()
    root = add_robot(REPO.parent / "data" / "scene_v2" / "robot")

    def aim(name, eye, target, res=(1280, 960), focal=24.0):
        rep.create.camera(position=tuple(eye), look_at=tuple(target), name=name, focal_length=focal)
        path = f"/Replicator/{name}_Xform/{name}"
        UsdGeom.Camera(stage_utils.get_current_stage().GetPrimAtPath(path)).GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
        cam = Camera(path, resolution=res)
        cam.initialize()
        return cam

    c = L.ROTOR_ORIGIN
    cams = {"overview": aim("overview", (0.9, -1.9, 2.0), (-0.25, 0.15, 1.0), focal=20.0),
            "centrifuge": aim("centrifuge", (c[0] + 0.45, c[1] - 0.75, c[2] + 0.75), (c[0], c[1], c[2] + 0.05), focal=28.0),
            "rotor": aim("rotor", (c[0] + 0.10, c[1] - 0.22, c[2] + 0.42), (c[0], c[1], c[2] - 0.01), focal=30.0),
            "rack": aim("rack", (L.RACK_ORIGIN[0] + 0.25, L.RACK_ORIGIN[1] - 0.33, L.BENCH_TOP + 0.28), tuple(L.RACK_ORIGIN + [0, 0, 0.03]), focal=30.0)}

    wrist = add_wrist_cameras()
    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    print("robot joints:", names, flush=True)
    q = np.zeros(len(names))
    q[names.index("rail_x")] = args.X
    q[names.index("lift_z")] = args.Z - L.LIFT_Z[0]
    rest = np.array([0.0, -1.9, 1.9, -1.57, -1.57, 0.0])
    found = both_arms_at_bore()
    report = {"mount": args.mount, "X": args.X, "Z": args.Z, "both_arms_at_bore": None}
    for side, pre in ((-1, "L_"), (1, "R_")):
        qa = rest * np.array([1, 1, 1, 1, 1, 1.0])
        if found is not None:
            qa = found[2][side]
        for k in range(6):
            q[names.index(f"{pre}j{k + 1}")] = qa[k]
    if found is not None:
        # Only the gripper arm is shown at the bore. The reach check does not test one arm against the other, and
        # with both tools coming in along the same bore axis they pass through each other (seen in the wrist views).
        lid_side = -found[1]
        park = RC.frame((0, 0, -1), (1, 0, 0), (args.X + lid_side * 0.30, 0.10, L.BENCH_TOP + 0.45))
        qp, _ = RC.reachable(park, L.arm_base(lid_side, args.X, args.Z, args.mount), args.X, args.Z, np.random.default_rng(2))
        pre = "L_" if lid_side < 0 else "R_"
        for k in range(6):
            q[names.index(f"{pre}j{k + 1}")] = (qp if qp is not None else rest)[k]
        report["both_arms_at_bore"] = {"bore": found[0], "gripper_arm": "right" if found[1] > 0 else "left", "other_arm": "parked"}
    print("pose:", json.dumps(report), flush=True)
    art.set_joint_positions(q.reshape(1, -1))
    art.set_joint_position_targets(q.reshape(1, -1))
    for _ in range(int(args.settle * 60)):
        app.update()

    # where did the free tubes come to rest?
    for name, (path, seat) in free.items():
        p = ls.get_prim_world_pose(path)
        z_axis = ls.quat_to_matrix(p[3:7])[:, 2]
        lid = ls.get_prim_world_pose(path + "_lid")
        report[name] = {"tip_from_seat_mm": [round(float(v) * 1000, 2) for v in (p[:3] - seat)],
                        "tilt_from_start_deg": None, "axis": [round(float(v), 4) for v in z_axis],
                        "lid_moved_mm": round(float(np.linalg.norm(lid[:3] - p[:3])) * 1000, 2)}
    jp = np.asarray(art.get_joint_positions()).reshape(-1)
    report["joint_error_max"] = float(np.abs(jp - q).max())
    for _ in range(12):
        app.update()
    for name, cam in cams.items():
        rgb = cam.get_current_frame()["rgb"]
        Image.fromarray(np.asarray(rgb)[..., :3]).save(str(out / f"scene2_{name}.png"))
    for tag, cam in wrist.items():
        Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3]).save(str(out / f"wrist_{tag}_at_rotor.png"))
    # second pose, for checking the wrist views only: right arm above the work stand, left arm above the rack
    rng = np.random.default_rng(1)
    X2 = -0.20
    q[names.index("rail_x")] = X2
    for side, pre, p in ((1, "R_", L.stand_nest(0) + (0, 0, 0.10)), (-1, "L_", L.rack_slot(4, 4) + (0, 0, 0.12))):
        s, why = RC.reachable(RC.frame((0, 0, -1), (1, 0, 0), p), L.arm_base(side, X2, args.Z, args.mount), X2, args.Z, rng)
        if s is None:
            print("second pose: no joint angles for", pre, why, flush=True)
            continue
        for k in range(6):
            q[names.index(f"{pre}j{k + 1}")] = s[k]
    art.set_joint_positions(q.reshape(1, -1))
    art.set_joint_position_targets(q.reshape(1, -1))
    for _ in range(40):
        app.update()
    for tag, cam in wrist.items():
        Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3]).save(
            str(out / f"wrist_{tag}_above_{'stand' if tag == 'R' else 'rack'}.png"))
    (out / "scene2_report.json").write_text(json.dumps(report, indent=1))
    print("SCENE2", json.dumps(report), flush=True)
    app.close()


if __name__ == "__main__":
    main()
