"""Scene 2 with the model in the control loop.

A simulator process that holds the scene and waits for commands. What the model gets back after each command:
  - pictures from the camera on each arm's end effector (R, L) and from one fixed third-person camera (T) that
    faces the robot from beyond the bench;
  - the robot's own state: joint angles, rail and lift positions, each tool point's pose (from the joint angles),
    finger travel, where each camera is, and the gap between the two arms.
It gets NO object positions. Where the stand, the tubes and the rotor's bores are has to come from the pictures.
The stand's position and the rotor's angle are drawn at random from --seed; the true values go only to
private.jsonl, which is for scoring after the episode.

What the model sends: target coordinates for a tool point (absolute, or a step), optionally a target orientation,
and the gripper. The arm's controller gets there by inverse kinematics along a straight line, as an industrial
arm's own controller does. The simulator stands still while the model thinks.

Guards that use only the robot's own joint angles and shape: a move stops before the arms come within 20 mm of
each other or an arm touches the robot's own column or cross beam, and stops when an arm is pressing on something
(a joint that stays behind its command).

Tasks (--task): "load": put the stand's tube into an empty rotor position.
                "open": open the snap lid of the tube in the stand, leaving the tube in the stand.

Commands are JSON files cmd_0000.json, cmd_0001.json, ... in --dir; replies out_NNNN.json + obs_NNNN_{R,L,T}.png.
    {"op": "look", "cams": ["R", "L", "T"]}
    {"op": "moves", "moves": [...], "cams": [...]}      moves run in order and stop at the first that fails
        {"arm": "R", "to": [x, y, z]}                   tool point to a position in the robot's frame (m)
        {"arm": "R", "d": [dx, dy, dz], "frame": "world" | "tool"}      a step
        ... either with "rot": [[..],[..],[..]] (target orientation, tool axes as columns) or
            "turn_tool": [rx, ry, rz] (rotation vector in the tool's own frame, rad); "speed": m/s (default 0.03);
            "point": "hook" positions the lid tool's hook instead of its suction cup (left arm only);
            "joints": true goes there by turning the joints steadily (for transfers through free space) instead of
            along a straight line
        {"arm": "R", "q": [six joint angles]}           straight to those joint angles (path checked first)
        {"arm": "R", "reconfigure": true}               same tool pose, another arm configuration with more room
                                                        on its joints (the arm swings: do it in free space)
        {"grip": 0.0 ... 1.0}                           right arm's gripper: 0 open, 1 closed; each finger goes to
                                                        that fraction of its 13 mm travel (force-limited)
        {"rail": x} / {"lift": z} / {"wait": seconds}
        {"pipette": uL}                                 volume the pipette should hold in its tip (0 pushes it all out)
        {"eject": 1 | 0}                                ejector fork down (pushes the tip off) / back up
        {"suction": 1 | 0}                              the suction cup on the L arm
    {"op": "quit"}

Usage (.venv-isaac, from the repo root):
    ..\\.venv-isaac\\Scripts\\python.exe fable_lab\\scene_v2\\sim\\loop2_server.py --out <dir> --seed 1 --task open
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--task", choices=["load", "open", "close", "unload", "pipette", "experiment", "uncap", "hand_move"], default="load")
ap.add_argument("--finger_force", type=float, default=None, help="N per finger (default 80)")
ap.add_argument("--idle_s", type=float, default=3600.0)
largs, _ = ap.parse_known_args()

import scene2 as S2  # noqa: E402  (starts the simulator; reads --out, --X, --Z, --mount)

import numpy as np  # noqa: E402
import clearance as CL  # noqa: E402

L, P, K, RC, ls, app, args = S2.L, S2.P, S2.K, S2.RC, S2.ls, S2.app, S2.args
MM = 0.001
T_FOCAL_MM = 14.5
ARM_MARGIN = 0.020          # the arms are kept at least this far apart (sphere model of both arms and tools)
BLOCKED_RAD = 0.012         # rad (0.7 degrees): a joint that stays this far behind its command means the arm is
                            # pressing on something. At 0.06 a tool resting on the rack went unnoticed (joints 1-2 degrees off).
TURN_RATE = 0.35            # rad/s: fastest turn of a tool
STROKE = S2.make_robot_urdf.FINGER_STROKE
# third-person camera: beyond the bench, high and to one side, FACING the robot, so the bench items, both end
# effectors and the inside of the centrifuge are in view past the centrifuge's open lid
T_EYE, T_LOOK = np.array([0.95, 1.30, 2.30]), np.array([-0.24, -0.02, 1.08])
HOOK = np.eye(4)
HOOK[:3, 3] = L.HOOK_POINT
POINTS = {"hook": HOOK}
POINTS["socket"] = np.eye(4)
POINTS["socket"][:3, 3] = L.CAP_POINT          # centre of the cap driver's mouth (only on the robot for task "uncap")


def cv_pose(R_usd, p):
    """Camera pose with OpenCV axes (x right, y down, z forward) from USD camera axes (x right, y up, z backward)."""
    return {"pos": [float(v) for v in p], "R": [[float(v) for v in row] for row in R_usd @ np.diag([1.0, -1.0, -1.0])]}


def rotvec_to_R(v):
    v = np.asarray(v, float)
    a = np.linalg.norm(v)
    if a < 1e-12:
        return np.eye(3)
    k = v / a
    Kx = np.array([[0, -k[2], k[1]], [k[2], 0, -k[0]], [-k[1], k[0], 0]])
    return np.eye(3) + math.sin(a) * Kx + (1 - math.cos(a)) * Kx @ Kx


def R_to_rotvec(R):
    c = np.clip((np.trace(R) - 1) / 2, -1, 1)
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


def margin(q):
    return float(np.minimum(q - K.LO, K.HI - q).min())


def main():
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils

    D = Path(args.out)
    D.mkdir(parents=True, exist_ok=True)
    # ground truth for scoring is kept OUTSIDE the episode folder, so whoever drives the episode cannot come across it
    (D.parent / "_private").mkdir(exist_ok=True)
    PRIV = D.parent / "_private" / (D.name + ".jsonl")
    rng = np.random.default_rng(largs.seed)
    # what this episode's scene looks like: hidden from the model
    L.STAND_ORIGIN = L.STAND_ORIGIN + np.array([rng.uniform(-0.03, 0.03), rng.uniform(-0.03, 0.03), 0.0])
    L.ROTOR_YAW_DEG = float(rng.uniform(0.0, 360.0))
    S2.FINGER_FORCE = largs.finger_force if largs.finger_force is not None else 80.0
    if True:
        # A firm hold for the lid: stiff position-controlled fingers, as on a geared parallel gripper. Squeezing
        # 0.15 mm past first contact then gives about 40 N. (Force-limited soft fingers at 40 N sank 1.5 mm into
        # the tube and threw it off the stand when they opened.)
        S2.FINGER_STIFFNESS, S2.FINGER_DAMPING = 2.5e5, 2.0e3
    if largs.task == "uncap" and not L.HAND_ARMS:
        import os as _os0
        _os0.environ["LAB_CAP_DRIVER"] = "1"       # the robot model then carries the screw-cap driver on the L tool
    free = S2.build_bench(largs.task)
    import os as _osw
    if _osw.environ.get("LOOP2_TEST_WEIGHT"):       # a keeper's check of the touch readings: a 50 g block, 20 x 20 x 40 mm, on the bench
        ls._box("/World/TestWeight", (0.02, 0.02, 0.04), (-0.12, 0.06, L.BENCH_TOP + 0.0205), "gray")
        ls.make_rigid_body("/World/TestWeight", 0.050, kinematic=False)
    root = S2.add_robot(S2.REPO.parent / "data" / "scene_v2" / "robot")
    wrist = S2.add_wrist_cameras()
    # the suction cup's hold: one joint per free tube, switched off until the cup takes hold of that tube
    import isaacsim.core.experimental.utils.stage as _su
    from pxr import Gf as _Gf, Usd as _Usd, UsdPhysics as _UP
    stage_now = _su.get_current_stage
    TOOL_LINK = next(str(pr.GetPath()) for pr in _Usd.PrimRange(stage_now().GetPrimAtPath("/World/Robot")) if pr.GetName() == "L_tool")
    import os as _os
    SUCTION_HOLD_N = float(_os.environ.get("SUCTION_HOLD_N", 4.0))        # what a 9 mm cup at a modest vacuum holds, roughly
    SUCTION_JOINTS = {}
    for _k, _h in enumerate(S2.HINGES):
        _j = _UP.FixedJoint.Define(stage_now(), f"/World/SuctionJoints/j{_k}")
        _j.CreateBody0Rel().SetTargets([TOOL_LINK])
        _j.CreateBody1Rel().SetTargets([_h["tube"]])
        _j.CreateLocalPos0Attr(_Gf.Vec3f(0.0, 0.0, 0.0))
        _j.CreateLocalRot0Attr(_Gf.Quatf(1.0))
        _j.CreateLocalPos1Attr(_Gf.Vec3f(0.0, 0.0, 0.0))
        _j.CreateLocalRot1Attr(_Gf.Quatf(1.0))
        _j.CreateExcludeFromArticulationAttr(True)
        _j.CreateBreakForceAttr(SUCTION_HOLD_N)
        _j.CreateBreakTorqueAttr(SUCTION_HOLD_N * 0.02)
        _j.CreateJointEnabledAttr(False)
        SUCTION_JOINTS[_h["tube"]] = f"/World/SuctionJoints/j{_k}"
    # the cap driver's hold on a cap: one sliding joint per screw cap (turns with the socket, can slide along its axis
    # against a 3 N retaining spring), switched off until the socket is down over that cap
    SOCKET_LINK = next((str(pr.GetPath()) for pr in _Usd.PrimRange(stage_now().GetPrimAtPath("/World/Robot")) if pr.GetName() == "L_cap_socket"), None)
    CAP_JOINTS = {}
    for _k, _s in enumerate(S2.SCREWS if SOCKET_LINK else []):
        _j = _UP.PrismaticJoint.Define(stage_now(), f"/World/CapJoints/j{_k}")
        _j.CreateBody0Rel().SetTargets([SOCKET_LINK])
        _j.CreateBody1Rel().SetTargets([_s["cap"]])
        _j.CreateAxisAttr("Z")
        _j.CreateLocalPos0Attr(_Gf.Vec3f(0.0, 0.0, 0.0))
        _j.CreateLocalRot0Attr(_Gf.Quatf(1.0))
        _j.CreateLocalPos1Attr(_Gf.Vec3f(0.0, 0.0, 0.0))
        _j.CreateLocalRot1Attr(_Gf.Quatf(1.0))
        _j.CreateExcludeFromArticulationAttr(True)
        _j.CreateJointEnabledAttr(False)
        _d = _UP.DriveAPI.Apply(_j.GetPrim(), "linear")
        _d.CreateTargetPositionAttr(0.0)
        _d.CreateStiffnessAttr(3000.0)
        _d.CreateDampingAttr(3.0)
        _d.CreateMaxForceAttr(3.0)
        CAP_JOINTS[_s["cap"]] = f"/World/CapJoints/j{_k}"
    rep.create.camera(position=tuple(T_EYE), look_at=tuple(T_LOOK), name="third", focal_length=T_FOCAL_MM)
    tpath = "/Replicator/third_Xform/third"
    UsdGeom.Camera(stage_utils.get_current_stage().GetPrimAtPath(tpath)).GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
    third = Camera(tpath, resolution=L.CAM_RES)
    third.initialize()
    cams = {"R": wrist["R"], "L": wrist["L"], "T": third}
    fwd = (T_LOOK - T_EYE) / np.linalg.norm(T_LOOK - T_EYE)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    T_POSE = {"pos": T_EYE.tolist(), "R": np.stack([right, np.cross(fwd, right), fwd], axis=1).tolist()}
    T_FOCAL_PX = T_FOCAL_MM / 20.955 * L.CAM_RES[0]
    C_tool = np.eye(4)                                   # wrist camera in the tool-flange frame (USD camera axes)
    C_tool[:3, :3], C_tool[:3, 3] = ls.wrist_camera_frame(L.CAM_EYE, L.CAM_TARGET, L.CAM_RIGHT), L.CAM_EYE
    import os as _os1
    HANDS = bool(L.HAND_ARMS)       # which arms carry a LEAP Hand: L.HAND_ARMS (from LAB_HANDS: leap_L = left only, leap = both)
    C_TOOL = {"R": C_tool, "L": C_tool}
    if HANDS:
        XELA = L.HAND_MODEL == "xela"       # the LEAP Hand with XELA touch skins (hand_xela.py) instead of the plain one
        HK = __import__("hand_xela" if XELA else "hand_kin")
        HAND = HK.Hand()
        PALM = L.palm_in_tool()
        PINCH_AX = np.array(L.HAND_PINCH_AXIS)
        if XELA:
            import xela_skin as XS
            SKIN = XS.Skin(HAND)
        C_hand = np.eye(4)
        C_hand[:3, :3], C_hand[:3, 3] = ls.wrist_camera_frame(L.HAND_CAM_EYE, (0.0, 0.0, L.HAND_TOOL_LEN), L.HAND_CAM_RIGHT), L.HAND_CAM_EYE
        C_TOOL = {a_: (C_hand if a_ in L.HAND_ARMS else C_tool) for a_ in ("R", "L")}

    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    idx = {n: names.index(n) for n in names}
    J = {"R": [idx[f"R_j{k}"] for k in range(1, 7)], "L": [idx[f"L_j{k}"] for k in range(1, 7)]}
    target = np.zeros(len(names))
    target[idx["rail_x"]], target[idx["lift_z"]] = args.X, args.Z - L.LIFT_Z[0]
    video = cv2.VideoWriter(str(D / "third_person.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, L.CAM_RES)
    video3 = cv2.VideoWriter(str(D / "three_views.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1920, 720))
    n_upd, sim_t, closest, events = [0], [0.0], [9.9], []
    hinge = next((h for h in S2.HINGES if "stand 0" in free and h["tube"] == free["stand 0"][0]), None)
    pip = S2.add_pipette(names)
    ctl = {"eject": False, "suction": False, "held": None, "cap": None, "cap_release": False, "cap_miss": False}      # held: (tube path, pose of the tube in the cup's frame)
    rotor_tubes = {n: v for n, v in free.items() if n.startswith("bore")}

    def XZ():
        return target[idx["rail_x"]], target[idx["lift_z"]] + L.LIFT_Z[0]

    def base(arm):
        return L.arm_base(1 if arm == "R" else -1, *XZ(), args.mount)

    def step(n=1):
        for _ in range(n):
            art.set_joint_position_targets(target.reshape(1, -1))
            app.update()
            for t in S2.update_latches():
                events.append({"t": round(sim_t[0], 2), "lid_released": t})
            for e in S2.update_threads():
                events.append({"t": round(sim_t[0], 2), **e})
            if THREAD_LOG and S2.SCREWS:
                s_ = S2.SCREWS[0]
                wc_ = ls.get_prim_world_pose(s_["cap"])
                wt_ = ls.get_prim_world_pose(s_["tube"])
                THREAD_LOG.write(json.dumps({"t": round(sim_t[0], 3), "angle": round(s_["angle"], 2), "on": s_["on"], "tight": s_["tight"],
                                             "cap_z": round(float(wc_[2]), 5), "cap_q": [round(float(v), 4) for v in wc_[3:7]],
                                             "tube_q": [round(float(v), 4) for v in wt_[3:7]]}) + chr(10))
            if SOCKET_LINK:
                socket_update()
            if TAXEL_EVERY:             # a keeper's check: every taxel reading at every update goes to taxels.jsonl
                for a_ in L.HAND_ARMS:
                    skin_read(a_)
            n_ev = len(pip.events)
            pip.update(1.0 / 60.0, ctl["eject"])
            suction_update()
            for e in pip.events[n_ev:]:
                if not (events and events[-1].get("event") == e["event"] and e["event"] in ("aspirated_air", "spilled", "pipette_without_tip")):
                    events.append({"t": round(sim_t[0], 2), **e})
                if e["event"] == "tip_on":
                    import liquids
                    pip.tip_liquid = liquids.LiquidBody(pip.tips[e["tip"]], liquids.TIP, 0.0, (0.15, 0.35, 0.90))
            n_upd[0] += 1
            sim_t[0] += 1.0 / 60.0
            if n_upd[0] % 4 == 0:
                f = np.asarray(third.get_current_frame()["rgb"])[..., :3]
                if f.size:
                    bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                    video.write(bgr)
                    # all three cameras side by side: third-person on the left, the two wrist cameras on the right
                    panel = np.zeros((720, 1920, 3), np.uint8)
                    panel[:, :1280] = bgr
                    for row, tag, name in ((0, "R", "right wrist camera (gripper)"), (1, "L", "left wrist camera (lid tool)")):
                        w = np.asarray(wrist[tag].get_current_frame()["rgb"])[..., :3]
                        if w.size:
                            panel[row * 360:(row + 1) * 360, 1280:] = cv2.resize(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), (640, 360))
                        cv2.putText(panel, name, (1290, row * 360 + 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
                    cv2.putText(panel, "third-person camera", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    video3.write(panel)
                    if n_upd[0] % 40 == 0:          # one current picture for the web tool
                        try:
                            cv2.imwrite(str(D / "live_tmp.jpg"), cv2.resize(bgr, (640, 360)))
                            (D / "live_tmp.jpg").replace(D / "live.jpg")
                        except OSError:
                            pass

    import os as _os2
    THREAD_LOG = open(D / "thread_log.jsonl", "w") if _os2.environ.get("LOOP2_THREAD_LOG") else None
    TAXEL_LOG = open(D / "taxels.jsonl", "w") if (HANDS and L.HAND_MODEL == "xela") else None      # every taxel reading taken, in full
    TAXEL_EVERY = bool(TAXEL_LOG) and bool(_os2.environ.get("LOOP2_TAXEL_EVERY"))
    CONTACT_DUMP = open(D / "contacts.jsonl", "w") if (TAXEL_EVERY and _os2.environ.get("LOOP2_CONTACT_DUMP")) else None

    def measured():
        return np.asarray(art.get_joint_positions()).reshape(-1)

    def cup_pose():
        return pose("L", RC.TOOL, measured()[J["L"]])

    def pose_T(path):
        a = ls.get_prim_world_pose(path)
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = ls.quat_to_matrix(a[3:7]), a[:3]
        return T

    def socket_update():
        """The cap driver's socket. It takes hold of a screw cap when it is down over it: the cap's top 3 to 8.5 mm
        inside the mouth, centred within 1 mm, within 5 degrees of the socket's axis. The cap then turns with the
        socket (splines) and is held in it by a 3 N retaining ring until the release pin pushes it out."""
        from pxr import Gf, UsdPhysics
        if ctl["cap"] is not None:
            if ctl["cap_release"]:
                UsdPhysics.PrismaticJoint(stage_now().GetPrimAtPath(CAP_JOINTS[ctl["cap"]])).GetJointEnabledAttr().Set(False)
                events.append({"t": round(sim_t[0], 2), "event": "cap_pushed_out_of_socket"})
                ctl["cap"] = None
            return
        if ctl["cap_release"]:
            return
        Ts = pose_T(SOCKET_LINK)
        for s in S2.SCREWS:
            Tc = pose_T(s["cap"])
            top = Tc[:3, 3] + Tc[:3, 2] * S2.CAP_H
            v = Ts[:3, 3] - top
            depth = float(v @ Ts[:3, 2])
            radial = float(np.linalg.norm(v - depth * Ts[:3, 2]))
            ang = math.degrees(math.acos(float(np.clip(-Ts[:3, 2] @ Tc[:3, 2], -1, 1))))
            if 0.003 <= depth <= 0.0085 and radial <= 0.001 and ang <= 5.0:
                rel = np.linalg.inv(Ts) @ Tc
                qr = ls.matrix_to_quat(rel[:3, :3])
                jt = UsdPhysics.PrismaticJoint(stage_now().GetPrimAtPath(CAP_JOINTS[s["cap"]]))
                jt.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(x) for x in rel[:3, 3]]))
                jt.GetLocalRot0Attr().Set(Gf.Quatf(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])))
                jt.GetJointEnabledAttr().Set(True)
                ctl["cap"] = s["cap"]
                events.append({"t": round(sim_t[0], 2), "event": "cap_in_socket", "depth_mm": round(depth * 1000, 2), "radial_mm": round(radial * 1000, 2)})
                break
            if depth > 0.001 and radial <= 0.012 and not ctl["cap_miss"]:
                ctl["cap_miss"] = True       # the hollow skirt is not solid here, so a real socket would have landed on the cap's edge
                events.append({"t": round(sim_t[0], 2), "event": "socket_came_down_off_centre", "radial_mm": round(radial * 1000, 2), "tilt_deg": round(ang, 1)})

    def suction_joint(tube_path, on=True, shift=0.0):
        """Join the tube to the cup (the L tool link) where it is now, or let it go. The joints exist from the
        start, switched off (making one while the simulator runs upsets the robot's controller)."""
        from pxr import Gf, UsdPhysics
        jt = UsdPhysics.FixedJoint(stage_now().GetPrimAtPath(SUCTION_JOINTS[tube_path]))
        if not on:
            jt.GetJointEnabledAttr().Set(False)
            return
        a, b = ls.get_prim_world_pose(TOOL_LINK), ls.get_prim_world_pose(tube_path)
        Ta, Tb = np.eye(4), np.eye(4)
        Ta[:3, :3], Ta[:3, 3] = ls.quat_to_matrix(a[3:7]), a[:3]
        Tb[:3, :3], Tb[:3, 3] = ls.quat_to_matrix(b[3:7]), b[:3]
        Tb[:3, 3] += Tb[:3, 2] * shift      # a real cup is soft: the lid ends up just touching its face, not inside it
        rel = np.linalg.inv(Ta) @ Tb
        qr = ls.matrix_to_quat(rel[:3, :3])
        jt.GetLocalPos0Attr().Set(Gf.Vec3f(*[float(x) for x in rel[:3, 3]]))
        jt.GetLocalRot0Attr().Set(Gf.Quatf(float(qr[0]), float(qr[1]), float(qr[2]), float(qr[3])))
        jt.GetJointEnabledAttr().Set(True)
        return rel

    def suction_update():
        """The suction cup. Switched on with its face on a tube's closed lid (within 1.5 mm of the lid's top, 3 mm
        of its centre, 12 degrees of its axis), it takes hold of that tube until switched off: the tube is joined
        to the cup by a joint that gives way above a few newtons, as a real cup of this size does. Enough for a 1 g
        tube, not enough to pull a lid's snap open, so it only takes hold of a lid that is snapped shut.
        The held tube stays an ordinary body that collides with everything, so it cannot be pushed through a seat,
        and a tube that is held back is pulled off the cup."""
        if not ctl["suction"]:
            if ctl["held"]:
                suction_joint(ctl["held"][0], False)
                events.append({"t": round(sim_t[0], 2), "event": "suction_released"})
                ctl["held"] = None
            return
        C = cup_pose()
        if ctl["held"] is None:
            for h in S2.HINGES:
                if not h["latched"]:
                    continue
                q = ls.get_prim_world_pose(h["tube"])
                Rt = ls.quat_to_matrix(q[3:7])
                top = q[:3] + Rt[:, 2] * (P.TUBE_LENGTH + P.LID_PLATE_H) * MM
                v = C[:3, 3] - top
                along = float(v @ Rt[:, 2])
                radial = float(np.linalg.norm(v - along * Rt[:, 2]))
                ang = math.degrees(math.acos(float(np.clip(-C[:3, 2] @ Rt[:, 2], -1, 1))))
                if -0.0015 <= along <= 0.0015 and radial <= 0.003 and ang <= 12.0:
                    Tt = np.eye(4)
                    Tt[:3, :3], Tt[:3, 3] = Rt, q[:3]
                    ctl["held"] = [h["tube"], suction_joint(h["tube"]), 0]          # the cup's soft lip (its last 1.5 mm) takes up the difference
                    events.append({"t": round(sim_t[0], 2), "event": "suction_holds", "tube": h["tube"]})
                    break
        elif ctl["held"]:
            path, rel, n_behind = ctl["held"]
            a, b = ls.get_prim_world_pose(TOOL_LINK), ls.get_prim_world_pose(path)      # both as the simulator last wrote them
            behind = float(np.linalg.norm(a[:3] + ls.quat_to_matrix(a[3:7]) @ rel[:3, 3] - b[:3]))
            ctl["held"][2] = n_behind + 1 if behind > 0.002 else 0
            if ctl["held"][2] >= 5:          # the joint gave way: the tube is no longer on the cup
                suction_joint(path, False)
                events.append({"t": round(sim_t[0], 2), "event": "suction_lost", "behind_mm": round(behind * 1000, 1)})
                ctl["held"] = None

    def posture(arm, q):
        """How good a joint solution is to work in: room on the joints, elbow high, elbow on the arm's own side."""
        b = base(arm)
        elbow = K.fk(np.asarray(q, float)[None], RC.TOOL, b)[1][0, 2, :3, 3]
        side = 1.0 if arm == "R" else -1.0
        return margin(q) + 2.0 * (elbow[2] - b[2, 3]) + 2.0 * side * (elbow[0] - b[0, 3])

    def pose(arm, tool, q=None):
        return K.fk((target[J[arm]] if q is None else q)[None], tool, base(arm))[0][0]

    def solve(arm, T, seed, tool):
        seeds = np.clip(seed + rng.normal(0, 0.05, size=(16, 6)) * np.linspace(0, 1, 16)[:, None], K.LO, K.HI)
        sols = K.ik(T, tool, base(arm), seeds=seeds, iters=60)
        if len(sols) == 0:
            return None
        s = sols[np.argmin(np.abs(sols - seed).max(axis=1))]
        return s if np.abs(s - seed).max() < 0.35 else None      # no jumps to another arm configuration

    def guard(arm, s, q):
        """Reason not to go from joint angles q to s, or None. Uses only the robot's own joint angles and shape."""
        other = "L" if arm == "R" else "R"
        pair = (lambda a: (a, target[J[other]])) if arm == "R" else (lambda a: (target[J[other]], a))
        gap, pa, pb = CL.arm_to_arm(*pair(s), *XZ(), args.mount)
        if gap < ARM_MARGIN and gap < CL.arm_to_arm(*pair(q), *XZ(), args.mount)[0]:
            return (f"the arms would come within {gap * 1000:.0f} mm of each other (right arm's {pa} / left arm's {pb}); "
                    f"the limit is {ARM_MARGIN * 1000:.0f} mm")
        side = 1 if arm == "R" else -1
        fgap, fpart = CL.arm_to_frame(s, side, *XZ(), args.mount)
        if fgap < 0.0 and fgap < CL.arm_to_frame(q, side, *XZ(), args.mount)[0]:
            return f"the arm's {fpart} would touch the robot's own column or cross beam"
        return None

    def own_way(frames, arm=None):
        """Does an arm posture stay clear of what the robot knows without looking: the floor, the bench top (a
        fixed height) and the bench's front edge. Nothing about any object on the bench."""
        for pt, r, _ in RC.body_points(frames, hand=L.has_hand(arm) if arm else None)[2:]:
            if pt[2] - r < 0.05:
                return "floor"
            if pt[1] + r > 0.0 and pt[2] - r < L.BENCH_TOP:
                return "bench"
        return None

    def blocked(arm):
        """Is the arm staying behind its command? Gives it a moment to catch up first."""
        err = 0.0
        for _ in range(30):
            err = float(np.abs(measured()[J[arm]] - target[J[arm]]).max())
            if err < BLOCKED_RAD:
                return None
            step()
        return f"the arm is not following its command (largest joint error {err:.3f} rad); it is pressing against something"

    def move(arm, p_goal, R_goal, speed, tool):
        """Straight line (and a steady turn) of a tool point; returns an error string or None."""
        T0 = pose(arm, tool)
        d = np.asarray(p_goal, float) - T0[:3, 3]
        rv = R_to_rotvec(R_goal @ T0[:3, :3].T)
        n = max(1, int(max(np.linalg.norm(d) / 0.0015, np.linalg.norm(rv) / 0.01)))
        per = max(1, int(math.ceil(max(np.linalg.norm(d) / n / max(speed, 1e-3), np.linalg.norm(rv) / n / TURN_RATE) * 60)))
        q = target[J[arm]].copy()
        for k in range(1, n + 1):
            T = np.eye(4)
            T[:3, :3] = rotvec_to_R(rv * k / n) @ T0[:3, :3]
            T[:3, 3] = T0[:3, 3] + d * k / n
            s = solve(arm, T, q, tool)
            if s is None:
                return (f"stopped {k - 1} of {n} steps in: the arm cannot continue along this line in its present configuration "
                        f"(joint limit or out of reach; smallest room on a joint now {math.degrees(margin(q)):.0f} deg)")
            why = guard(arm, s, q)
            if why:
                return f"stopped {k - 1} of {n} steps in: {why}"
            q = s
            target[J[arm]] = q
            step(per)
            closest[0] = min(closest[0], CL.arm_to_arm(target[J['R']], target[J['L']], *XZ(), args.mount)[0])
            why = blocked(arm)
            if why:
                return f"stopped {k} of {n} steps in: {why}"
        return None

    def move_joints(arm, p_goal, R_goal, tool):
        """A transfer through free space: go to the goal pose by turning the joints steadily, in whichever arm
        posture gets there with the most room, instead of dragging the tool along a straight line (which runs
        into joint limits on long moves). The whole joint path is checked first: arm against arm, arm against the
        robot's own frame, and arm against the floor and the bench top. Objects on the bench are NOT known to it."""
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_goal, p_goal
        q0 = target[J[arm]].copy()
        sols = K.ik(T, tool, base(arm), n_seeds=128, iters=120, rng=rng)
        if len(sols) == 0:
            return "no joint solution reaches that pose"
        X, Z = XZ()
        why = "blocked"
        for s in sorted(sols, key=lambda s: np.abs(s - q0).max() - 0.5 * margin(s)):
            path = [q0 + (s - q0) * u for u in np.linspace(0, 1, 25)[1:]]
            frames = K.fk(np.array(path), RC.TOOL, base(arm))[1]
            hit = next((own_way(f, arm) for f in frames if own_way(f, arm)), None)
            if hit:
                why = "the way there passes through the " + hit
                continue
            prev, bad = q0, None
            for q in path:
                bad = guard(arm, q, prev)
                if bad:
                    break
                prev = q
            if bad:
                why = bad
                continue
            n = max(20, int(np.abs(s - q0).max() / 0.5 * 60))
            for k in range(1, n + 1):
                u = k / n
                u = u * u * (3 - 2 * u)
                target[J[arm]] = q0 + (s - q0) * u
                step()
                closest[0] = min(closest[0], CL.arm_to_arm(target[J['R']], target[J['L']], *XZ(), args.mount)[0])
            return blocked(arm)
        return "no clear way there: " + why

    def joints_to(arm, s):
        q0 = target[J[arm]].copy()
        if np.any(s < K.LO) or np.any(s > K.HI):
            return "those joint angles are outside the arm's working limits"
        X, Z = XZ()
        path = [q0 + (s - q0) * u for u in np.linspace(0, 1, 25)[1:]]
        for f in K.fk(np.array(path), RC.TOOL, base(arm))[1]:
            hit = own_way(f, arm)
            if hit:
                return "the way there passes through the " + hit
        prev = q0
        for q in path:
            bad = guard(arm, q, prev)
            if bad:
                return bad
            prev = q
        n = max(20, int(np.abs(s - q0).max() / 0.5 * 60))
        for k in range(1, n + 1):
            u = k / n
            u = u * u * (3 - 2 * u)
            target[J[arm]] = q0 + (s - q0) * u
            step()
            closest[0] = min(closest[0], CL.arm_to_arm(target[J['R']], target[J['L']], *XZ(), args.mount)[0])
        return blocked(arm)

    def reconfigure(arm):
        """Same tool pose, the joint solution with the most room on its joints; swings there in joint space."""
        q0 = target[J[arm]].copy()
        sols = K.ik(pose(arm, RC.TOOL), RC.TOOL, base(arm), n_seeds=96, iters=120, rng=rng)
        sols = [s for s in sols if np.abs(s - q0).max() > 0.3]
        if not sols:
            return "no other configuration reaches this pose", None
        sols = [s for s in sols if margin(s) > margin(q0) + 0.17]          # only if it gains at least 10 degrees of room
        if not sols:
            return f"no configuration with clearly more room (now {math.degrees(margin(q0)):.0f} deg)", None
        best = max(sols, key=lambda s: posture(arm, s))
        n = max(30, int(np.abs(best - q0).max() / 0.4 * 60))
        for k in range(1, n + 1):
            s = q0 + (best - q0) * k / n
            why = guard(arm, s, target[J[arm]])
            if why:
                return f"stopped part-way through the swing: {why}", None
            target[J[arm]] = s
            step()
            why = blocked(arm)
            if why:
                return f"stopped part-way through the swing: {why}", None
        return None, f"room on the joints {math.degrees(margin(q0)):.0f} -> {math.degrees(margin(best)):.0f} deg"

    def hand_q(arm, src):
        """The 16 hand angles of one arm, in hand_kin.HAND_ORDER, from a full joint vector."""
        return np.array([src[idx[f"{arm}_h{n}"]] for n in HK.HAND_ORDER])

    def palm_world(arm, jp):
        return pose(arm, RC.TOOL, jp[J[arm]]) @ np.linalg.inv(RC.TOOL) @ PALM

    TOUCH_HZ = [60.0]           # impulse in the contact report -> newtons; set from a known weight at start (touch_calibrate)

    def touch_calibrate():
        """The pipette hangs by its collar on the stand's two flat prongs and weighs mass x g. Whatever holds it up
        must push with that, so the upward impulse in the contact report tells how impulses turn into newtons.
        (A tube resting in a rack hole is no good for this: friction on the hole's wall carries part of its weight.)"""
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        path = S2.PIP["pipette"]
        headers, data = get_physx_simulation_interface().get_contact_report()
        up = 0.0
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if path in (a0, a1) and not (a0.startswith(path) and a1.startswith(path)):
                s = 1.0 if a0 == path else -1.0
                for c in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]:
                    up += s * c.impulse.z
        weight = L.PIPETTE["mass"] * 9.81
        hz = weight / abs(up) if abs(up) > 1e-9 else float("nan")
        print(f"touch calibration: hanging pipette weighs {weight:.5f} N, upward impulse in the report {up:.3e} N s -> {hz:.1f} per second", flush=True)
        if hz == hz and 30.0 < hz < 480.0:
            TOUCH_HZ[0] = 60.0 if abs(hz - 60.0) < abs(hz - 240.0) else 240.0
        return {"measured_per_s": None if hz != hz else round(hz, 1), "used_per_s": TOUCH_HZ[0]}

    def touch_forces():
        """Force on every hand part from things that are not the robot, in newtons, averaged over the last
        update (1/60 s): what a pressure skin on that part would feel."""
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        headers, data = get_physx_simulation_interface().get_contact_report()
        out = {}
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            for mine, other in ((a0, a1), (a1, a0)):
                if mine in S2.HAND_PARTS and not other.startswith("/World/Robot"):
                    imp = np.zeros(3)
                    for c in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]:
                        imp += (c.impulse.x, c.impulse.y, c.impulse.z)
                    e = out.setdefault(S2.HAND_PARTS[mine], {"N": 0.0, "touching": set()})
                    e["N"] += float(np.linalg.norm(imp)) * TOUCH_HZ[0]
                    e["touching"].add(other.split("/")[-1])
        return out

    def tip_press(arm):
        """How hard the index's and the thumb's fingertips are being pressed, newtons."""
        if XELA:
            F = skin_read(arm)[0]
            return {f: float(F[SKIN.patch_ids[pt], 2].sum()) for f, pt in (("index", "tip_if"), ("thumb", "tip_th"))}
        tf = touch_forces()
        return {f: tf.get(f"{arm}_hand_{HK.TIP_LINK[f]}", {"N": 0.0})["N"] for f in ("index", "thumb")}

    def hand_link_poses(arm):
        """World pose of every link of one hand, as the simulator has it now: {link name: 4x4}."""
        out = {}
        for path, name in S2.HAND_PARTS.items():
            if name.startswith(arm + "_hand_"):
                w = ls.get_prim_world_pose(path)
                T = np.eye(4)
                T[:3, :3], T[:3, 3] = ls.quat_to_matrix(w[3:7]), w[:3]
                out[name[len(arm) + 6:]] = T
        return out

    def skin_read(arm):
        """What the hand's 368 taxels read now: (F (368, 3) = shear x, shear y, press in each taxel's own axes;
        force of contacts that fell on bare plastic, N; link poses). Every contact point and friction anchor the
        simulator reports between a hand link and anything that is not this arm is handed to xela_skin."""
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        headers, data, anchors = get_physx_simulation_interface().get_full_contact_report()
        poses = hand_link_poses(arm)
        inv = {k: np.linalg.inv(T) for k, T in poses.items()}
        contacts = []
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            for mine, other, sgn in ((a0, a1, 1.0), (a1, a0, -1.0)):
                name = S2.HAND_PARTS.get(mine)
                if name and name.startswith(arm + "_hand_") and not other.split("/")[-1].startswith(arm + "_"):
                    Ti = inv[name[len(arm) + 6:]]
                    pts = list(data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data])
                    pts += list(anchors[h.friction_anchors_offset:h.friction_anchors_offset + h.num_friction_anchors_data])
                    for k_, c in enumerate(pts):
                        f = sgn * TOUCH_HZ[0] * np.array((c.impulse.x, c.impulse.y, c.impulse.z))
                        if CONTACT_DUMP:        # a keeper's check: the simulator's raw contacts on the hand
                            CONTACT_DUMP.write(json.dumps({"t": round(sim_t[0], 3), "link": name, "other": other.split("/")[-1], "kind": "point" if k_ < h.num_contact_data else "friction",
                                                           "pos": [round(float(v), 5) for v in (c.position.x, c.position.y, c.position.z)], "force": [round(float(v), 4) for v in f]}) + chr(10))
                        if f @ f > 0.0:
                            contacts.append((name[len(arm) + 6:], (Ti @ np.array((c.position.x, c.position.y, c.position.z, 1.0)))[:3], Ti[:3, :3] @ f))
        F, missed = SKIN.read(contacts)
        if TAXEL_LOG:
            nz = np.nonzero(np.abs(F).sum(1) > 0)[0]
            TAXEL_LOG.write(json.dumps({"t": round(sim_t[0], 3), "arm": arm, "on_bare_plastic_N": round(missed, 3),
                                        "taxels": {int(i): [round(float(v), 3) for v in F[i]] for i in nz}}) + chr(10))
        return F, missed, poses

    PART_NAMES = {"palm_lower": "palm", "mcp_joint": "index knuckle", "pip": "index base", "dip": "index middle", "fingertip": "index tip",
                  "mcp_joint_2": "middle knuckle", "pip_2": "middle base", "dip_2": "middle middle", "fingertip_2": "middle tip",
                  "mcp_joint_3": "ring knuckle", "pip_3": "ring base", "dip_3": "ring middle", "fingertip_3": "ring tip",
                  "pip_4": "thumb knuckle", "thumb_pip": "thumb base", "thumb_dip": "thumb middle", "thumb_fingertip": "thumb tip"}

    def hands_state(jp):
        tf = {} if XELA else touch_forces()
        out = {}
        for arm in L.HAND_ARMS:
            q, qt = hand_q(arm, jp), hand_q(arm, target)
            Pw = palm_world(arm, jp)
            h = {"joints": {}, "tips": {}, "servo_effort_Nm": {}, "touch_N": {}}
            for i, f in enumerate(HK.FINGERS):
                q4 = q[4 * i:4 * i + 4]
                h["joints"][f] = [round(float(v), 3) for v in q4]
                h["tips"][f] = [round(float(v), 5) for v in (Pw @ np.append(HK.tip(HAND, f, q4), 1.0))[:3]]
                # a position servo pushes in proportion to how far it is from its command, up to its limit
                h["servo_effort_Nm"][f] = [round(float(np.clip(math.degrees(a - b) * S2.HAND_STIFFNESS, -0.95, 0.95)), 2) for a, b in zip(qt[4 * i:4 * i + 4], q4)]
            for part, e in tf.items():
                if not XELA and part.startswith(arm + "_hand_") and e["N"] > 0.02:
                    h["touch_N"][PART_NAMES[part[len(arm) + 6:]]] = round(e["N"], 2)
            if XELA:
                del h["touch_N"]
                F, _, poses = skin_read(arm)
                h["touch"] = SKIN.summary(F, poses)
            out[arm] = h
        return out

    def hand_move(arm, q16, speed=1.0):
        """Drive one hand's 16 joints to q16 (HAND_ORDER) at up to `speed` rad/s."""
        q16 = np.clip(np.asarray(q16, float), HAND.lo, HAND.hi)
        q0 = hand_q(arm, target)
        n = max(1, int(float(np.abs(q16 - q0).max()) / max(0.05, speed) * 60))
        for i in range(1, n + 1):
            for nm, a0, a1 in zip(HK.HAND_ORDER, q0, q16):
                target[idx[f"{arm}_h{nm}"]] = a0 + (a1 - a0) * i / n
            step()
        step(15)

    def hand_command(mv):
        """{"hand": "R"|"L", ...}: "fingers": {finger: [4 angles]}, or "tips": {finger: [x, y, z]} (world frame, or
        "frame": "palm"), or "shape": "open" | "ready" | "pinch" (with "gap_mm": distance between the thumb's and the
        index's tip centres) | "fist". Optional "speed" in rad/s."""
        arm = mv["hand"]
        if arm not in L.HAND_ARMS:
            return f"arm {arm} has no hand", None
        q = hand_q(arm, target).copy()
        sl = {f: slice(4 * i, 4 * i + 4) for i, f in enumerate(HK.FINGERS)}
        notes = []
        if "shape" in mv:
            s = mv["shape"]
            if s == "open":
                q[:] = 0.0
            elif s == "fist":
                for f in ("index", "middle", "ring"):
                    q[sl[f]] = (1.5, 0.0, 1.3, 1.0)
                q[sl["thumb"]] = (1.2, 1.0, 0.8, 0.8)
            elif s == "pinch" and "until_N" in mv:
                # grip by touch: close thumb and index on the pinch point, a quarter of a millimetre at a time, until
                # both tips feel the asked force (or the smallest gap is reached)
                want = float(mv["until_N"])
                c = np.array(L.HAND_PINCH_PALM)
                tp = {f: HK.tip(HAND, f, q[sl[f]]) for f in ("index", "thumb")}
                gap = float(min(L.HAND_READY_GAP + 0.015, np.linalg.norm(tp["index"] - tp["thumb"])))
                stop = float(mv.get("min_gap_mm", L.HAND_MIN_GAP * 1000.0)) / 1000.0
                felt = {"index": 0.0, "thumb": 0.0}
                touching = False
                while True:
                    for f, sgn in (("index", 1.0), ("thumb", -1.0)):
                        q4, miss = HK.finger_ik(HAND, f, c + sgn * gap / 2 * PINCH_AX, q0=q[sl[f]])
                        if miss > 1e-3:
                            return f"the {f} cannot reach its place for a {gap * 1000:.1f} mm gap", None
                        q[sl[f]] = q4
                    for nm, a_ in zip(HK.HAND_ORDER, q):
                        target[idx[f"{arm}_h{nm}"]] = a_
                    step(3)
                    felt = tip_press(arm)
                    if min(felt.values()) >= want or gap <= stop:
                        break
                    qm = hand_q(arm, measured())            # where the fingertips really are: they must not be driven into each other
                    if np.linalg.norm(HK.tip(HAND, "index", qm[sl["index"]]) - HK.tip(HAND, "thumb", qm[sl["thumb"]])) < 2 * L.HAND_TIP_R + 0.0005:
                        touching = True
                        break
                    gap -= 0.00025
                step(15)
                felt = {f: round(v, 2) for f, v in tip_press(arm).items()}
                return None, f"closed to a {gap * 1000:.2f} mm gap between tip centres; the tips feel {felt} N" + ("" if min(felt.values()) >= 0.8 * want else " (the asked force was not reached" + (": the two fingertips met each other)" if touching else ")"))
            elif s in ("pinch", "ready"):
                gap = L.HAND_READY_GAP if s == "ready" else float(mv.get("gap_mm", 25.0)) / 1000.0
                c = np.array(L.HAND_PINCH_PALM)
                for f, sgn in (("index", 1.0), ("thumb", -1.0)):          # the index comes from +x of the palm, the thumb from -x
                    q4, miss = HK.finger_ik(HAND, f, c + sgn * gap / 2 * PINCH_AX, q0=np.array(L.HAND_PINCH_Q[f]))
                    if miss > 1e-3:
                        return f"the {f} cannot reach its place for that gap (misses by {miss * 1000:.1f} mm)", None
                    q[sl[f]] = q4
                if s == "ready":                                          # the other two fingers folded out of the way
                    q[sl["middle"]] = q[sl["ring"]] = (1.4, 0.0, 1.2, 0.6)
            else:
                return f"unknown shape {s!r}", None
        for f, a in mv.get("fingers", {}).items():
            q[sl[f]] = a
        if "tips" in mv:
            Pw = np.eye(4) if mv.get("frame") == "palm" else palm_world(arm, measured())
            for f, p in mv["tips"].items():
                pl = (np.linalg.inv(Pw) @ np.append(np.asarray(p, float), 1.0))[:3]
                q4, miss = HK.finger_ik(HAND, f, pl, q0=q[sl[f]])
                if miss > 1e-3:
                    return f"the {f} tip cannot get there (closest it gets is {miss * 1000:.1f} mm away)", None
                q[sl[f]] = q4
        hand_move(arm, q, float(mv.get("speed", 1.0)))
        return None, "; ".join(notes) or None

    def state():
        jp = measured()
        X, Z = float(jp[idx["rail_x"]]), float(jp[idx["lift_z"]] + L.LIFT_Z[0])
        out = {"sim_time_s": round(sim_t[0], 2), "rail_x": X, "lift_z": Z, "arms": {}, "cameras": {}}
        if HANDS:
            out["hands"] = hands_state(jp)
        if "R" not in L.HAND_ARMS:
            out["gripper_finger_travel_mm"] = [round(float(jp[idx[f"R_finger_{t}"]]) * 1000, 2) for t in "ab"]
            out["gripper_fully_open_gap_mm"] = 2 * STROKE * 1000
        for arm in ("R", "L"):
            T = pose(arm, RC.TOOL, jp[J[arm]])
            F = T @ np.linalg.inv(RC.TOOL)
            Cw = F @ C_TOOL[arm]
            out["arms"][arm] = {"joints": [round(float(v), 4) for v in jp[J[arm]]], "tool_point": [round(float(v), 5) for v in T[:3, 3]],
                                "tool_axes_columns": [[round(float(v), 5) for v in row] for row in T[:3, :3]],
                                "least_room_on_a_joint_deg": round(math.degrees(margin(jp[J[arm]])), 1)}
            if arm == "L" and "L" not in L.HAND_ARMS:
                out["arms"][arm]["hook_point"] = [round(float(v), 5) for v in (F @ HOOK)[:3, 3]]
            out["cameras"][arm] = {**cv_pose(Cw[:3, :3], Cw[:3, 3]), "focal_px": L.CAM_FOCAL_PX, "size": list(L.CAM_RES)}
        out["cameras"]["T"] = {**T_POSE, "focal_px": T_FOCAL_PX, "size": list(L.CAM_RES)}
        gap, pa, pb = CL.arm_to_arm(jp[J["R"]], jp[J["L"]], X, Z, args.mount)
        out["gap_between_arms_mm"] = {"now": round(gap * 1000, 1), "between": f"right arm's {pa} / left arm's {pb}",
                                      "smallest_this_command": round(min(closest[0], gap) * 1000, 1)}
        out["pipette"] = {"volume_commanded_ul": round(pip.cmd, 1), "ejector": int(ctl["eject"])}
        out["suction"] = int(ctl["suction"])
        if SOCKET_LINK:
            k_ = idx["L_cap_socket"]
            out["cap_driver"] = {"socket_turned_rev": round(-float(jp[k_]) / (2 * math.pi), 3),
                                 "motor_behind_its_command_deg": round(abs(math.degrees(float(target[k_] - jp[k_]))), 1),
                                 "release_pin": int(ctl["cap_release"]),
                                 "socket_mouth": [round(float(v), 5) for v in pose_T(SOCKET_LINK)[:3, 3]]}
        return out

    def truth():
        row = {"t": round(sim_t[0], 2), "stand_lid_open_deg": round(S2.lid_open_deg(hinge), 1) if hinge else None,
               "stand_lid_latched": hinge["latched"] if hinge else None, "suction_holds": ctl["held"][0] if ctl["held"] else None,
               "pipette": pip.report(), "tips": {n: [float(v) for v in ls.get_prim_world_pose(p_)[:3]] for n, p_ in pip.tips.items() if n in pip.used}}
        for name, (path, seat) in free.items():
            p = ls.get_prim_world_pose(path)
            Rm = ls.quat_to_matrix(p[3:7])
            row[name] = {"pos": [float(v) for v in p[:3]], "axis": [float(v) for v in Rm[:, 2]], "tab": [float(v) for v in Rm[:, 0]]}
        if largs.task == "experiment":
            row["steps_done"] = steps_update()
        for s in S2.SCREWS:
            c = ls.get_prim_world_pose(s["cap"])
            row["screw cap"] = {"turned_deg": round(s["angle"], 1), "tight": s["tight"], "on_thread": s["on"], "in_socket": ctl["cap"] == s["cap"],
                                "pos": [float(v) for v in c[:3]]}
        return row

    def in_bore(path):
        p = ls.get_prim_world_pose(path)
        z = ls.quat_to_matrix(p[3:7])[:, 2]
        best = None
        for i in range(P.ROTOR_N):
            e, ax, _ = L.rotor_bore(i)
            s = e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM
            d = float(np.linalg.norm(p[:3] - s))
            if best is None or d < best["tip_from_seat_mm"] / 1000:
                best = {"bore": i, "tip_from_seat_mm": round(d * 1000, 2),
                        "axis_error_deg": round(math.degrees(math.acos(float(np.clip(z @ ax, -1, 1)))), 2)}
        return best

    STEPS = ["1 lid opened", "2 solvent added (100 uL)", "3 lid closed", "4 tube in the rotor", "5 tube back in the stand",
             "6 lid opened again", "7 solvent moved to the collection tube"]
    cmd_k = [0]
    steps = {}                      # step -> what was measured when it was first found done; a step counts only after the one before

    def steps_update():
        """Private: which steps of the experiment are done, in order. Looked at after every command."""
        path = free["stand 0"][0]
        ul = pip.report()["containers_ul"]
        st = seated_in_stand(path)
        in_stand = st["tube_from_stand_seat_mm"] < 2.0 and st["tube_tilt_deg"] < 5.0
        lid = S2.lid_open_deg(hinge)
        n = len(steps)
        if n == 0 and in_stand and lid > 60.0:
            steps[STEPS[0]] = {"lid_open_deg": round(lid, 1), **st}
        elif n == 1 and abs(ul["sample tube"] - 100.0) <= 5.0 and pip.volume < 0.5:
            steps[STEPS[1]] = {"sample_tube_ul": ul["sample tube"], "reagent_tube_ul": ul["reagent tube"]}
        elif n == 2 and hinge["latched"] and lid < 3.0:
            steps[STEPS[2]] = {"lid_open_deg": round(lid, 1), "sample_tube_ul": ul["sample tube"]}
        elif n == 3:
            b = in_bore(path)
            if b["tip_from_seat_mm"] < 0.6 and b["axis_error_deg"] < 1.5 and ctl["held"] is None and hinge["latched"]:
                steps[STEPS[3]] = b
        elif n == 4 and in_stand and ctl["held"] is None:
            steps[STEPS[4]] = st
        elif n == 5 and in_stand and lid > 60.0:
            steps[STEPS[5]] = {"lid_open_deg": round(lid, 1), **st}
        elif n == 6 and ul["collection tube"] >= 90.0 and pip.volume < 0.5:
            steps[STEPS[6]] = {"collection_tube_ul": ul["collection tube"], "sample_tube_ul": ul["sample tube"]}
        if len(steps) > n:
            steps[STEPS[n]]["t"], steps[STEPS[n]]["command"] = round(sim_t[0], 2), cmd_k[0]
        return list(steps)

    def seated_in_stand(path):
        p = ls.get_prim_world_pose(path)
        z = ls.quat_to_matrix(p[3:7])[:, 2]
        return {"tube_from_stand_seat_mm": round(float(np.linalg.norm(p[:3] - S2.STAND_SEAT)) * 1000, 2),
                "tube_tilt_deg": round(math.degrees(math.acos(float(np.clip(z[2], -1, 1)))), 2)}

    def judge():
        """Private: was the task done?"""
        if largs.task == "hand_move":       # the sample tube stands in the back stand's empty hole
            path = free["stand 0"][0]
            p = ls.get_prim_world_pose(path)
            z = ls.quat_to_matrix(p[3:7])[:, 2]
            seat2 = L.stand_nest(1) + np.array([0.0, 0.11, 0.0]) - np.array([0, 0, P.TUBE_LENGTH * MM])
            res = {"tube_from_back_stand_seat_mm": round(float(np.linalg.norm(p[:3] - seat2)) * 1000, 2),
                   "tube_tilt_deg": round(math.degrees(math.acos(float(np.clip(z[2], -1, 1)))), 2), "lid_still_shut": bool(hinge["latched"])}
            res["success"] = bool(res["tube_from_back_stand_seat_mm"] < 2.0 and res["tube_tilt_deg"] < 5.0)
            return res
        if largs.task == "uncap":
            s = S2.SCREWS[0]
            tp, cp = ls.get_prim_world_pose(s["tube"]), ls.get_prim_world_pose(s["cap"])
            top = tp[:3] + ls.quat_to_matrix(tp[3:7])[:, 2] * P.TUBE_LENGTH * MM
            res = {"cap_turned_deg": round(s["angle"], 1), "cap_off_thread": not s["on"], "cap_from_tube_top_mm": round(float(np.linalg.norm(cp[:3] - top)) * 1000, 1),
                   "cap_still_in_socket": ctl["cap"] == s["cap"], **seated_in_stand(s["tube"])}
            res["success"] = bool(res["cap_off_thread"] and res["cap_from_tube_top_mm"] > 20.0 and res["tube_from_stand_seat_mm"] < 2.0 and res["tube_tilt_deg"] < 5.0)
            return res
        if largs.task == "experiment":
            steps_update()
            rpt = pip.report()
            bad = [e["event"] for e in events if e.get("event") in ("spilled", "aspirated_air", "ejected_with_liquid", "pipette_without_tip", "suction_lost")]
            return {"steps_done": len(steps), "steps": steps, "containers_ul": rpt["containers_ul"], "in_tip_ul": rpt["in_tip_ul"],
                    "tips_used": rpt["tips_used"], "faults": bad, **seated_in_stand(free["stand 0"][0]),
                    "success": bool(len(steps) == len(STEPS) and not [b for b in bad if b in ("spilled", "ejected_with_liquid")])}
        if largs.task == "unload":           # any tube that started in the rotor now stands in the stand's empty nest
            best = min((seated_in_stand(v[0]) | {"tube": n} for n, v in rotor_tubes.items()), key=lambda r: r["tube_from_stand_seat_mm"])
            best["success"] = bool(best["tube_from_stand_seat_mm"] < 2.0 and best["tube_tilt_deg"] < 5.0)
            return best
        path, seat = free["stand 0"]
        if largs.task in ("open", "close"):
            res = {"lid_open_deg": round(S2.lid_open_deg(hinge), 1), "lid_snapped_shut": bool(hinge["latched"]), **seated_in_stand(path)}
            ok_lid = res["lid_open_deg"] > 60.0 if largs.task == "open" else (hinge["latched"] and res["lid_open_deg"] < 3.0)
            res["success"] = bool(ok_lid and res["tube_from_stand_seat_mm"] < 2.0 and res["tube_tilt_deg"] < 5.0)
            return res
        if largs.task == "pipette":
            rpt = pip.report()
            bad = [e for e in events if e.get("event") in ("spilled", "aspirated_air", "ejected_with_liquid", "pipette_without_tip")]
            res = {"sample_tube_ul": rpt["containers_ul"].get("sample tube"), "reagent_tube_ul": rpt["containers_ul"].get("reagent tube"),
                   "in_tip_ul": rpt["in_tip_ul"], "tip_still_on": rpt["tip"] is not None, "faults": [e["event"] for e in bad], **seated_in_stand(path)}
            res["success"] = bool(abs(res["sample_tube_ul"] - 100.0) <= 5.0 and not bad and res["tube_tilt_deg"] < 5.0 and res["tube_from_stand_seat_mm"] < 2.0)
            return res
        p = ls.get_prim_world_pose(path)
        z = ls.quat_to_matrix(p[3:7])[:, 2]
        best = None
        for i in range(P.ROTOR_N):
            e, ax, _ = L.rotor_bore(i)
            s = e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM
            d = float(np.linalg.norm(p[:3] - s))
            if best is None or d < best["tip_from_seat_mm"] / 1000:
                best = {"bore": i, "tip_from_seat_mm": round(d * 1000, 2),
                        "axis_error_deg": round(math.degrees(math.acos(float(np.clip(z @ ax, -1, 1)))), 2)}
        best["success"] = bool(best["tip_from_seat_mm"] < 0.6 and best["axis_error_deg"] < 1.5)
        return best

    # start: tools above the bench in front of each arm, 0.27 m either side of the column. The poses do not depend on
    # where anything on the bench is. The two joint solutions are chosen together: most room on the joints, and the
    # arms at least 80 mm apart.
    cands = {}
    for arm, sx in (("R", 0.27), ("L", -0.27)):
        T = RC.frame((0, 0, -1), (1, 0, 0), (args.X + sx, 0.24, L.BENCH_TOP + 0.38))
        sols = K.ik(T, RC.TOOL, base(arm), n_seeds=160, iters=120, rng=np.random.default_rng(5))
        cands[arm] = [s for s, fr in zip(sols, K.fk(sols, RC.TOOL, base(arm))[1]) if own_way(fr, arm) is None] if len(sols) else []
    pairs = [(a, b) for a in cands["R"] for b in cands["L"] if CL.arm_to_arm(a, b, args.X, args.Z, args.mount)[0] > 0.08]
    if not pairs:
        raise RuntimeError("start pose: no pair of joint solutions keeps the arms 80 mm apart")
    target[J["R"]], target[J["L"]] = max(pairs, key=lambda ab: min(margin(ab[0]), margin(ab[1])) + 0.2 * (posture("R", ab[0]) + posture("L", ab[1])))
    if HANDS:                   # a hand starts in the 'ready' shape
        for arm in L.HAND_ARMS:
            c = np.array(L.HAND_PINCH_PALM)
            for f, sgn in (("index", 1.0), ("thumb", -1.0)):
                q4, _ = HK.finger_ik(HAND, f, c + sgn * L.HAND_READY_GAP / 2 * PINCH_AX, q0=np.array(L.HAND_PINCH_Q[f]))
                for nm, a_ in zip(HK.FINGERS[f], q4):
                    target[idx[f"{arm}_h{nm}"]] = a_
            for f in ("middle", "ring"):
                for nm, a_ in zip(HK.FINGERS[f], (1.4, 0.0, 1.2, 0.6)):
                    target[idx[f"{arm}_h{nm}"]] = a_
    art.set_joint_positions(target.reshape(1, -1))
    step(90)
    TOUCH_CAL = touch_calibrate()
    with open(PRIV, "a") as f:
        f.write(json.dumps({"touch_calibration": TOUCH_CAL}) + chr(10))
        f.write(json.dumps({"seed": largs.seed, "task": largs.task, "stand_origin": L.STAND_ORIGIN.tolist(), "rotor_yaw_deg": L.ROTOR_YAW_DEG, **truth()}) + "\n")
    HANDS_TEXT = GRIPPER_AND_HAND_TEXT = None
    if HANDS and XELA:
        GRIPPER_AND_HAND_TEXT = (
            "R carries a two-finger gripper (fingers close along the tool's y axis; the gripping pads are the last 5 mm of the fingers and "
            f"the tool point is at their middle; each finger pushes with up to {S2.FINGER_FORCE:.0f} N; the fingers are stiff and "
            "position-controlled: grip g leaves each pad face 13*(1-g) mm from the tool axis, 0 is fully open): it is the holding hand. "
            "L carries a LEAP Hand covered in touch sensors (see 'hands'): it is the working hand. There is no suction cup, hook or cap "
            "driver on this robot. A move stops by itself if the arms would come within 20 mm of each other or of the robot's own column, "
            "or if the arm is pressing on something; the reply says so. The robot can slide along the bench (rail) and up and down (lift). "
            "To turn something held in the hand's fingers about the tool axis, turn the whole hand with the arm: "
            "{\"arm\": \"L\", \"d\": [0, 0, 0], \"turn_tool\": [0, 0, angle]} turns the tool about its own z axis (radians; with the hand "
            "pointing down, a positive angle is clockwise seen from above). The arm's last joint has a limited range, so a long turn has to "
            "be made in several bites: turn, let go, turn back, take hold again.")
        HANDS_TEXT = (
            "The L arm carries a LEAP Hand fitted with XELA uSkin touch sensors: three fingers (index, middle, ring) and a thumb, four "
            "joints each, every joint turned by its own small servo (0.95 N m at most). It is a big hand: the palm is 126 x 160 mm and "
            "63 mm thick, each fingertip is 39 mm wide. It is mounted palm-down: with the tool pointing down the palm faces down, and "
            "the thumb and the index hang straight down from it, the index on the tool's +x side and the thumb on the -x side, their "
            "pulps facing each other along the tool's x axis. The arm's 'tool point' is the place between them where they meet (the "
            "pinch point), 93 mm below the palm's face; the palm reaches from 115 mm on the -x side of the tool axis to 46 mm on the +x "
            "side and from 25 mm on the -y side to 101 mm on the +y side; the middle and ring fingers are on the +y side. "
            "Joint angles, base to tip, radians: for index, middle and ring [knuckle curl, sideways swing, middle curl, tip curl]; for the "
            "thumb its four joints in order. 0 is the straight, open hand (fingers sticking out along the tool's +x, thumb along -y); "
            "positive curls. "
            "Each fingertip's sensing skin is a half cylinder 15 mm in radius around the finger; 'tips' in the state are points on those "
            "cylinders' axes 17 mm from each finger's end, in the robot frame: the skin is 15.3 mm from that point, and the finger reaches "
            "17 mm beyond it (so when the tool point is level with something, the fingertips reach 17 mm below it). "
            "Commands (inside 'moves'): {\"hand\": \"L\", \"shape\": \"open\" | \"ready\" | \"pinch\" | \"fist\"} - 'ready' holds thumb "
            "and index with 31 mm between their skins either side of the pinch point, the other two fingers folded away; 'pinch' takes "
            "\"gap_mm\", the distance between the thumb's and the index's tip points (30.6 mm more than the gap between their skins: "
            "30.6 means touching); or, to grip by touch, {\"hand\": \"L\", \"shape\": \"pinch\", \"until_N\": f} closes thumb and index "
            "slowly on the pinch point until BOTH fingertips' skins read a press of f newtons; it gives up when the commanded gap reaches "
            "\"min_gap_mm\" (default 20: the servos push harder the further the command is beyond where the fingers are stopped) or when "
            "the two fingertips meet each other; the reply says the gap it ended at and what each tip reads; "
            "{\"hand\": \"L\", \"fingers\": {\"index\": [a, b, c, d], ...}} sets joint angles; {\"hand\": \"L\", \"tips\": {\"index\": [x, y, z], "
            "...}} puts tip points at places in the robot frame (or \"frame\": \"palm\"); optional \"speed\" in rad/s (default 1). "
            "Feeling: 'hands' in the state gives the joint angles, the tip points, 'servo_effort_Nm' (how hard each joint's servo is "
            "pushing: near zero when free, rising when the finger is held back), and 'touch': what the skin reads. The skin has 368 "
            "three-axis taxels in 18 patches: a curved patch of 30 on each fingertip ('index tip', 'middle tip', 'ring tip', 'thumb "
            "tip'), flat 4x4 patches (4.25 x 4.7 mm apart) on each finger's two lower segments ('index middle', 'index base', ...), "
            "under each finger's root on the palm ('index root', ...) and on the thumb ('thumb pad', 'thumb base'), and three 4x6 patches "
            "(7.25 mm apart) on the palm ('palm lower', 'palm middle', 'palm upper'). Each taxel reads up to 14.7 N in steps of 0.001 N. "
            "'touch' lists every patch that feels something: 'press_N' (total force pressing into the skin), 'shear_N' and 'shear_dir' "
            "(total force dragging along the skin, and which way the skin is being dragged, robot frame), 'at' (the middle of the "
            "pressure, robot frame), 'facing' (which way the skin faces there), 'taxels_touched', 'peak_N' (the hardest-pressed taxel) and "
            "'map_N' (the press on every taxel of the patch: for a flat patch its rows; for a fingertip six strips that go around the "
            "finger from one side over the pulp to the other side, each strip listed from the finger's end toward its base). A patch "
            "not listed feels nothing. The skin only feels what touches it: the backs and plastic edges of the fingers feel nothing. "
            "The press on 'thumb tip' and on 'index tip' is how hard a pinched thing is gripped; shear on them is its weight or its "
            "resistance to being turned or pulled. The skins are rubber-like (they grip better than bare plastic). The fingers do not "
            "collide with each other or with the palm in this simulator, so keep them from crossing. The hand's camera sits beside the "
            "palm on the -y side and looks at the pinch point from across the pinch line: the thumb is on the left of its picture and "
            "the index on the right.")
    if HANDS and not XELA:
        GRIPPER_AND_HAND_TEXT = (
            "R carries a two-finger gripper (fingers close along the tool's y axis; the gripping pads are the last 5 mm of the fingers and "
            f"the tool point is at their middle; each finger pushes with up to {S2.FINGER_FORCE:.0f} N; the fingers are stiff and "
            "position-controlled: grip g leaves each pad face 13*(1-g) mm from the tool axis, 0 is fully open): it is the holding hand. "
            "L carries a LEAP Hand (see 'hands'): it is the working hand. There is no suction cup, hook or cap driver on this robot. "
            "A move stops by itself if the arms would come within 20 mm of each other or of the robot's own column, or if the arm is "
            "pressing on something; the reply says so. The robot can slide along the bench (rail) and up and down (lift). "
            "To turn something held in the hand's fingers about the tool axis, turn the whole hand with the arm: "
            "{\"arm\": \"L\", \"d\": [0, 0, 0], \"turn_tool\": [0, 0, angle]} turns the tool about its own z axis (radians; with the hand "
            "pointing down, a positive angle is clockwise seen from above). The arm's last joint has a limited range, so a long turn has to "
            "be made in several bites: turn, let go, turn back, take hold again.")
        HANDS_TEXT = (
            ("Each arm carries" if len(L.HAND_ARMS) == 2 else "The L arm carries") + " a LEAP Hand: three fingers (index, middle, ring) and a thumb, four joints each, every joint turned by its "
            "own small servo (0.95 N m at most, so a fingertip can push with roughly 10 N). The hand is mounted palm-down: with the tool "
            "pointing down, the palm faces down, the straight fingers point along the tool's x axis and curl down toward the work, and "
            "the thumb comes up from the other side to meet the index tip. The arm's 'tool point' is the place in front of the palm where "
            "the thumb's and the index's tips meet (the pinch point), 130 mm from the palm's face. "
            "Joint angles, base to tip, radians: for index, middle and ring [knuckle curl, sideways swing, middle curl, tip curl]; for the "
            "thumb its four joints in order. 0 is the straight, open hand; positive curls. "
            "Each fingertip is a rounded cap about 21 mm thick and 35 mm wide; 'tips' in the state are the CENTRES of those caps (their "
            "surface is about 10 mm from the centre), in the robot frame. "
            "Commands (inside 'moves'): {\"hand\": \"R\", \"shape\": \"open\" | \"ready\" | \"pinch\" | \"fist\"} - 'ready' holds thumb "
            "and index 45 mm apart either side of the pinch point with the other two fingers folded away; 'pinch' takes \"gap_mm\", the "
            "distance between the thumb's and the index's tip centres (about 20 mm more than the gap between their surfaces); or, to grip "
            "by touch, {\"hand\": \"L\", \"shape\": \"pinch\", \"until_N\": f} closes thumb and index slowly on the pinch point until BOTH "
            "tips feel f newtons (optional \"min_gap_mm\", default 12, where it gives up), and the reply says the gap it ended at and what "
            "each tip feels; "
            "{\"hand\": \"R\", \"fingers\": {\"index\": [a, b, c, d], ...}} sets joint angles; {\"hand\": \"R\", \"tips\": {\"index\": [x, y, z], "
            "...}} puts fingertip centres at points in the robot frame (or \"frame\": \"palm\"); optional \"speed\" in rad/s (default 1). "
            "Feeling: 'hands' in the state gives, for each hand, the joint angles, the fingertip centres, 'servo_effort_Nm' (how hard each "
            "joint's servo is pushing: near zero when free, rising when the finger is held back), and 'touch_N': the force in newtons on "
            "each part of the hand that is touching something other than the robot (palm; knuckle, base, middle and tip of each finger): "
            "the hand's touch sensors. The force on the thumb tip and on the index tip is how hard a pinched object is being gripped. "
            "A part not listed feels nothing. The fingertips are rubber-like (they grip better than bare plastic). The fingers do not "
            "collide with each other or with the palm in this simulator, so keep them from crossing. The hand's camera sits on the palm's "
            "edge between thumb and index and looks out at the pinch point.")
    if HANDS and largs.task == "uncap":
        UNCAP_HAND = (" The cap is 13 mm across and 8 mm tall and sits on top of the tube; it needs about 0.12 N m to break loose (so the "
                      "fingertips must press on it firmly while turning) and comes off after about one and a quarter turns "
                      "counter-clockwise seen from above. A cap that is off its thread is loose: it stays only if it is held.")
    else:
        UNCAP_HAND = ""
    tasks = {"hand_move": "The closed tube standing in the FRONT work stand (beside the open tube with liquid) is to be picked up and stood "
                          "in the EMPTY hole of the BACK work stand (beside the open empty tube there), upright and seated, lid still closed. "
                          "Use the hands. Leave the other tubes alone.",
             "uncap": "The tube standing in the front work stand has a SCREW cap (orange). Unscrew the cap and take it off, leaving the "
                      "tube standing upright in its hole. The tube is free to turn in its hole, so it must be held while the cap is turned. "
                      "When the cap is off, lift it at least 3 cm clear of the tube; it may stay in the cap driver or in the hand." + UNCAP_HAND,
             "experiment": "Run this experiment, in this order. The SAMPLE tube is the closed, empty tube standing in the front work stand; "
                           "beside it in the same stand is the open SOLVENT tube (it has liquid in it and is fixed in place); the open, empty "
                           "COLLECTION tube stands in the second stand behind (also fixed in place). "
                           "1. Open the sample tube's snap lid (swing it back past 60 degrees; lifting the tab takes about 20 N, so hold the tube). "
                           "2. With the pipette and a fresh tip, move 100 uL from the solvent tube into the sample tube; eject the tip into the "
                           "waste bin (the open box beside the tip rack). "
                           "3. Close the sample tube's lid until it snaps shut (pressed fully down onto the tube). "
                           "4. Put the sample tube into an EMPTY position of the centrifuge rotor. "
                           "5. Take the sample tube out of the rotor again and stand it in its hole in the front work stand (in the rotor only "
                           "the lid shows: the suction cup on the L arm can hold a tube by its closed lid). "
                           "6. Open the sample tube's lid again. "
                           "7. With the pipette and another fresh tip, move the 100 uL from the sample tube into the collection tube; eject the tip "
                           "into the waste bin. The centrifuge is not run (its rotor does not turn in this simulator).",
             "load": "Take the closed tube that stands in the work stand and put it into an EMPTY position of the centrifuge rotor.",
             "close": "The tube in the work stand that has NO liquid in it stands with its lid open. Close that lid until it snaps shut, and "
                      "leave the tube standing in the stand. (The other open tube, with liquid, is to be left alone.) A lid snaps shut "
                      "when it is pressed fully down onto the tube.",
             "unload": "Take one tube out of the centrifuge rotor and stand it in the EMPTY hole of the work stand. In the rotor only a "
                       "tube's lid shows, so it cannot be gripped there: the suction cup on the L arm can hold a tube by its closed lid.",
             "pipette": "Move 100 uL of liquid from the open tube that has liquid in it to the other open tube, both in the work stand, with "
                        "the pipette: take the pipette from its stand with the gripper, push its nozzle into a fresh tip in the tip rack, draw "
                        "100 uL, dispense it into the empty tube, and eject the tip into the waste bin (the open box beside the tip rack).",
             "open": "Open the snap lid of the tube that stands in the work stand (swing it back past 60 degrees) and leave the tube standing "
                     "in the stand. Lifting the lid's tab takes about 20 N, so the tube has to be held while the tab is lifted."}
    (D / "task.json").write_text(json.dumps({
        "task": tasks[largs.task],
        "hands": HANDS_TEXT if HANDS else None,
        "arms": "(this robot carries hands: see 'hands')" if len(L.HAND_ARMS) == 2 else GRIPPER_AND_HAND_TEXT if HANDS else "R carries a two-finger gripper (fingers close along the tool's y axis; the gripping pads are the last 5 mm of the "
                f"fingers and the tool point is at their middle; each finger pushes with up to {S2.FINGER_FORCE:.0f} N; the fingers are stiff and "
                "position-controlled: grip g leaves each pad face 13*(1-g) mm from the tool axis, 0 is fully open). L carries the lid tool: "
                "a suction cup at its tool point and a thin hook. Suction: {\"suction\": 1} switched on with the cup's face flat on a tube's "
                "CLOSED lid (centred within 3 mm, within 1.5 mm of touching, tool axis within 12 degrees of the tube's) takes hold of that "
                "tube; it then moves with the cup until {\"suction\": 0}. The state does not say whether it took hold: look. "
                "The cup's last 1.5 mm is a soft lip. It holds about 4 N: plenty for a tube, but a tube that is held back or pushed "
                "against something hard comes off the cup. "
                f"The hook: in the tool's own frame, measured from the cup (the tool point), in mm as (x, y, z along the tool axis), its lip is at "
                f"(0, {L.HOOK_POINT[1] * 1000:.1f}, {(L.HOOK_POINT[2] - L.TOOL_LEN) * 1000:.1f}): it hangs on a stem far out to the side along +y "
                "and reaches further than the cup; the lip points along +y, is 6 mm long, 4 mm wide and 1.5 mm thick, and 'hook_point' in the "
                "state is the middle of the lip's upper face. "
                + ("The L tool also carries a CAP DRIVER for screw caps: a small motor turning a hollow socket whose axis is parallel to "
                   f"the tool axis. In the tool's own frame, measured from the cup in mm, the centre of the socket's mouth is at (0, {L.CAP_Y * 1000:.0f}, "
                   f"{(L.CAP_MOUTH_Z - L.TOOL_LEN) * 1000:.0f}): on the side opposite the hook, reaching 12 mm further than the cup. The socket is "
                   f"{L.CAP_SOCKET['od'] * 1000:.0f} mm across outside, {L.CAP_SOCKET['bore'] * 1000:.1f} mm inside and {L.CAP_SOCKET['depth'] * 1000:.0f} mm deep. "
                   "Lowered straight down over a cap (centred within 1 mm, within 5 degrees of the cap's axis, the cap's top 3 to 8 mm inside) "
                   "its splines take hold of the cap; a retaining ring then keeps the cap in the socket with about 3 N. "
                   "{\"spin\": revolutions} turns the socket at half a turn per second: positive unscrews (counter-clockwise seen from above). "
                   "The motor gives at most 0.5 N m. {\"cap_release\": 1} pushes the cap out of the socket (then {\"cap_release\": 0}). "
                   "'cap_driver' in the state gives how far the socket has turned, how far the motor is behind its command (a large value "
                   "means it is stalled), and where the socket's mouth is. The state does not say whether the socket has hold of a cap. "
                   "A screw cap of this kind comes off after about one and a quarter turns. "
                   if SOCKET_LINK else "") +
                "The pipette is a separate hand-held instrument hanging by its collar in a forked stand: a slim shaft with the nozzle at its "
                "lower end, a thicker body above it (the part to grip), a collar, and a knob on top. Its plunger and tip ejector are electric: "
                "{\"pipette\": uL} sets the volume it holds in its tip (0 pushes everything out), {\"eject\": 1} pushes the tip off "
                "(then {\"eject\": 0}). A tip goes on when the nozzle is pushed 4 to 9 mm into the tip's open top, straight and centred. "
                "A move stops by itself if the arms would come within 20 mm of each other or of the robot's own column, or if the arm "
                "is pressing on something; the reply says so. The robot can slide along the bench (rail) and up and down (lift).",
        "frames": "Robot frame: x along the bench, y from the robot into the bench, z up, metres. Tool axes: z from the wrist out "
                  "through the tool point, y the closing direction. Camera poses use x right, y down, z forward in the picture.",
        "known_dimensions_mm": {"tube_length": P.TUBE_LENGTH, "tube_body_diameter": P.TUBE_BODY_OD, "tube_rim_diameter": P.TUBE_RIM_OD,
                                "rim_thickness": P.TUBE_RIM_H, "lid_above_rim": P.LID_PLATE_H, "lid_plate_diameter": P.LID_PLATE_OD,
                                "lid_tab_tip_from_tube_axis": P.LID_TAB_REACH, "lid_tab_width": P.LID_TAB_W, "lid_tab_thickness": P.LID_TAB_H,
                                "lid_hinge_from_tube_axis": P.LID_HINGE_X, "rotor_positions": P.ROTOR_N,
                                "pipette_nozzle_end_to_body_start": L.PIPETTE["shaft_top"] * 1000,
                                "pipette_body_diameter": 2000 * L.PIPETTE["body_r"], "pipette_body_length": (L.PIPETTE["body_top"] - L.PIPETTE["shaft_top"]) * 1000,
                                "pipette_collar_diameter": 2000 * L.PIPETTE["flange_r"], "pipette_total_length": L.PIPETTE["top"] * 1000,
                                "pipette_tip_length": L.TIP_LENGTH * 1000, "screw_cap_diameter": S2.CAP_D * 1000, "screw_cap_height": S2.CAP_H * 1000, "bore_angle_from_vertical_deg": P.ROTOR_ANGLE, "bore_diameter": P.ROTOR_BORE_D,
                                "tube_tip_radius_from_rotor_axis": P.ROTOR_MAX_R, "bench_top_height": L.BENCH_TOP * 1000},
        "start": state()}, indent=1))
    print("LOOP2 READY", flush=True)

    smallest_gap = [9999.0]
    k, last = 0, time.time()
    while True:
        cmd_k[0] = k
        cf = D / f"cmd_{k:04d}.json"
        if not cf.exists():
            if time.time() - last > largs.idle_s:
                break
            time.sleep(0.2)
            continue
        time.sleep(0.05)
        try:
            cmd = json.loads(cf.read_text())
        except Exception:
            time.sleep(0.2)
            continue
        reply = {"k": k, "results": []}
        closest[0] = 9.9
        if cmd.get("op") == "quit":
            break
        try:
            for mv in (cmd.get("moves", []) if cmd.get("op") == "moves" else []):
                err, info = None, None
                if "hand" in mv and HANDS:
                    err, info = hand_command(mv)
                elif "grip" in mv and "R" in L.HAND_ARMS:
                    err = "this robot has hands, not a gripper: use {\"hand\": ...}"
                elif ("suction" in mv or mv.get("point") == "hook") and "L" in L.HAND_ARMS:
                    err = "the left arm carries a hand: it has no suction cup or hook"
                elif "grip" in mv:
                    # Fingers move together and slowly at first: a squeeze let go in one step threw the 1 g tube out
                    # of the stand (the two sides do not let go in the same instant).
                    g0, g1 = target[idx["R_finger_a"]], float(np.clip(mv["grip"], 0, 1)) * STROKE
                    n = max(1, int(abs(g1 - g0) / 0.010 * 60) + 30)
                    for i in range(1, n + 1):
                        s = i / n
                        s = s * s * (3 - 2 * s)
                        target[idx["R_finger_a"]] = target[idx["R_finger_b"]] = g0 + (g1 - g0) * s
                        step()
                    step(20)
                elif "wait" in mv:
                    step(int(min(float(mv["wait"]), 10.0) * 60))
                elif "pipette" in mv:                     # volume to hold in the tip, uL
                    pip.command(float(mv["pipette"]))
                    step(int(abs(pip.cmd - pip.volume) / 150.0 * 60) + 20)
                elif "eject" in mv:                       # 1: push the tip off the pipette; 0: ejector back
                    ctl["eject"] = bool(mv["eject"])
                    step(40)
                elif "spin" in mv and SOCKET_LINK:        # the cap driver: revolutions, + unscrews (counter-clockwise seen from above)
                    a0 = target[idx["L_cap_socket"]]
                    rev = float(np.clip(mv["spin"], -5.0, 5.0))
                    n = max(1, int(abs(rev) / 0.5 * 60))
                    for i in range(1, n + 1):
                        target[idx["L_cap_socket"]] = a0 - 2 * math.pi * rev * i / n     # the socket's axis points down at the cap
                        step()
                    step(20)
                elif "cap_release" in mv and SOCKET_LINK: # 1: release pin out (pushes the cap out of the socket); 0: pin back
                    ctl["cap_release"] = bool(mv["cap_release"])
                    step(30)
                elif "suction" in mv:                     # 1: suction on; 0: off
                    ctl["suction"] = bool(mv["suction"])
                    step(30)
                elif "rail" in mv or "lift" in mv:
                    key, lo, hi, off = ("rail_x", *L.RAIL_X, 0.0) if "rail" in mv else ("lift_z", 0.0, L.LIFT_Z[1] - L.LIFT_Z[0], L.LIFT_Z[0])
                    asked = float(mv.get("rail", mv.get("lift"))) - off
                    goal = float(np.clip(asked, lo, hi))
                    if abs(goal - asked) > 1e-6:      # never go part of the way and call it done
                        reply["results"].append({"move": mv, "ok": False, "error": f"out of range: the {'rail' if 'rail' in mv else 'lift'} "
                                                 f"goes from {lo + off:.2f} to {hi + off:.2f}; nothing moved"})
                        break
                    a0 = target[idx[key]]
                    n = max(2, int(abs(goal - a0) / 0.15 * 60))
                    for i in range(1, n + 1):
                        target[idx[key]] = a0 + (goal - a0) * i / n
                        step()
                        err = blocked("R") or blocked("L")
                        if err:
                            err = "stopped while sliding: " + err
                            break
                elif mv.get("reconfigure"):
                    err, info = reconfigure(mv["arm"])
                elif "q" in mv:                           # straight to given joint angles, path checked first
                    err = joints_to(mv["arm"], np.asarray(mv["q"], float))
                else:
                    arm = mv["arm"]
                    tool = POINTS[mv["point"]] if (mv.get("point") in POINTS and arm == "L") else RC.TOOL
                    T0 = pose(arm, tool)
                    if "to" in mv:
                        p = np.asarray(mv["to"], float)
                    else:
                        d = np.asarray(mv.get("d", [0, 0, 0]), float)
                        p = T0[:3, 3] + (T0[:3, :3] @ d if mv.get("frame") == "tool" else d)
                    Rg = T0[:3, :3]
                    if "rot" in mv:
                        u, _, vt = np.linalg.svd(np.asarray(mv["rot"], float))
                        Rg = u @ vt
                    elif "turn_tool" in mv:
                        Rg = T0[:3, :3] @ rotvec_to_R(mv["turn_tool"])
                    if mv.get("joints"):
                        err = move_joints(arm, p, Rg, tool)
                    else:
                        err = move(arm, p, Rg, float(np.clip(mv.get("speed", 0.03), 0.002, 0.10)), tool)
                    step(6)
                reply["results"].append({"move": mv, "ok": err is None, **({"error": err} if err else {}), **({"info": info} if info else {})})
                if err:
                    break
        except Exception as ex:
            reply["results"].append({"ok": False, "error": repr(ex)})
        step(2)
        reply["state"] = state()
        smallest_gap[0] = min(smallest_gap[0], reply["state"]["gap_between_arms_mm"]["smallest_this_command"])
        for c in cmd.get("cams", ["R", "L", "T"]):
            if c in cams:
                img = np.asarray(cams[c].get_current_frame()["rgb"])[..., :3]
                cv2.imwrite(str(D / f"obs_{k:04d}_{c}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        with open(PRIV, "a") as f:
            f.write(json.dumps({"k": k, **truth()}) + "\n")
        with open(D / "joints.jsonl", "a") as f:
            f.write(json.dumps({"k": k, "R": target[J["R"]].tolist(), "L": target[J["L"]].tolist(), "gap_mm": reply["state"]["gap_between_arms_mm"]}) + "\n")
        (D / f"out_{k:04d}.tmp").write_text(json.dumps(reply))
        (D / f"out_{k:04d}.tmp").replace(D / f"out_{k:04d}.json")
        k, last = k + 1, time.time()
    step(60)
    res = {"seed": largs.seed, "task": largs.task, "commands": k, "sim_time_s": round(sim_t[0], 1),
           "smallest_gap_between_arms_mm": smallest_gap[0], "events": events, **judge()}
    res["success"] = bool(res["success"] and smallest_gap[0] > 0.0)       # arms through each other is not a success
    with open(PRIV, "a") as f:
        f.write(json.dumps({"final": res}) + "\n")
    with open(D.parent / "_private" / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"dir": D.name, **res}) + "\n")
    video.release()
    video3.release()
    print("LOOP2 DONE", json.dumps(res), flush=True)
    app.close()


if __name__ == "__main__":
    main()
