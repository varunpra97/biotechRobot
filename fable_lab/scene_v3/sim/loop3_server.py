"""Scene 3, driven one command at a time from outside: ONE Seeed Studio reBot Arm B601-RS bolted to the bench, its
own two-finger gripper, a RealSense D405 on its wrist and one fixed third-person camera.

Same file protocol as scene 2's loop2_server.py: a driver writes cmd_NNNN.json into the episode folder, this
program carries it out and writes out_NNNN.json (what was done, the robot's own state, camera poses) and the
pictures obs_NNNN_W.png (wrist) and obs_NNNN_T.png (third person). The simulator tells the driver NOTHING about
where any object is; what is true is written only to ../_private/<episode>.jsonl, for scoring.

    {"op": "look", "cams": ["W", "T"]}
    {"op": "moves", "cams": [...], "moves": [...]}       moves run in order and stop at the first that fails
        {"to": [x, y, z]}                         tool point to a place, along a straight line
        {"d": [dx, dy, dz], "frame": "world" | "tool"}     a step
            with either: "rot": [[..],[..],[..]]    target orientation, the tool's x, y, z axes as COLUMNS
                         "turn_tool": [rx, ry, rz]   a turn, rotation vector in the tool's own frame (rad)
            "speed": m/s (default 0.03)
            "joints": true   go there by turning the joints steadily (a transfer through free space)
        {"q": [six joint angles]}                 straight to those joint angles
        {"grip_mm": g}                            distance between the two jaw faces, 0 (shut) .. 100
        {"wait": seconds}
    {"op": "quit"}

Tasks: "load" (the tube standing in the work stand goes into any place of the centrifuge's rotor), "unload" (a
tube from the rotor goes into the stand's empty hole). The tasks of scene 2 that need two hands, a pipette on a
tool or a hand are not here.

    ../.venv-isaac/Scripts/python.exe fable_lab/scene_v3/sim/loop3_server.py --out ../data/scene_v3/fable/<episode> --seed 1 --task load
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--task", choices=["load", "unload"], default="load")
ap.add_argument("--idle_s", type=float, default=3600.0)
largs, _ = ap.parse_known_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene3 as S3  # noqa: E402  (starts the simulator; reads --out)

import numpy as np  # noqa: E402

S2, L, L3, P, K, ls, app, args = S3.S2, S3.L, S3.L3, S3.P, S3.K, S3.ls, S3.app, S3.args
MM = 0.001
BLOCKED_RAD = 0.012         # rad: a joint that stays this far behind its command means the arm is pressing on something
TURN_RATE = 0.35            # rad/s: fastest turn of the tool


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
    import omni.timeline
    from isaacsim.core.prims import Articulation

    D = Path(args.out)
    D.mkdir(parents=True, exist_ok=True)
    (D.parent / "_private").mkdir(exist_ok=True)        # ground truth is kept outside the episode folder
    PRIV = D.parent / "_private" / (D.name + ".jsonl")
    rng = np.random.default_rng(largs.seed)
    # what this episode's scene looks like: hidden from the driver
    L.STAND_ORIGIN = L.STAND_ORIGIN + np.array([rng.uniform(-0.02, 0.02), rng.uniform(-0.02, 0.02), 0.0])
    L.ROTOR_YAW_DEG = float(rng.uniform(0.0, 360.0))
    free, root, links, wrist, C, third = S3.build(largs.task)
    cams = {"W": wrist, "T": third}
    eye, look = np.array(L3.THIRD_EYE), np.array(L3.THIRD_LOOK)
    fwd = (look - eye) / np.linalg.norm(look - eye)
    right = np.cross(fwd, [0, 0, 1.0])
    right /= np.linalg.norm(right)
    T_POSE = {"pos": eye.tolist(), "R": np.stack([right, np.cross(fwd, right), fwd], axis=1).tolist()}
    T_FOCAL_PX = L3.THIRD_FOCAL_MM / 20.955 * L3.WRIST_RES[0]
    W_FOCAL_PX = L3.WRIST_RES[0] / 2 / math.tan(math.radians(L3.WRIST_HFOV_DEG / 2))
    BASE = L3.arm_base(L.BENCH_TOP)

    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    idx = {n: names.index(n) for n in names}
    J = [idx[n] for n in S3.ARM_JOINTS]
    F = [idx[n] for n in S3.FINGER_JOINTS]
    target = np.zeros(len(names))
    video = cv2.VideoWriter(str(D / "third_person.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, L3.WRIST_RES)
    video2 = cv2.VideoWriter(str(D / "two_views.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1920, 540))
    n_upd, sim_t, events = [0], [0.0], []
    hinge = next((h for h in S2.HINGES if "stand 0" in free and h["tube"] == free["stand 0"][0]), None)
    rotor_tubes = {n: v for n, v in free.items() if n.startswith("bore")}

    def step(n=1):
        for _ in range(n):
            art.set_joint_position_targets(target.reshape(1, -1))
            app.update()
            for t in S2.update_latches():
                events.append({"t": round(sim_t[0], 2), "lid_released": t})
            n_upd[0] += 1
            sim_t[0] += 1.0 / 60.0
            if FORCE_LOG:               # a keeper's check: every contact force on the free tubes and their lids
                headers, data, anchors = get_physx_simulation_interface().get_full_contact_report()
                for h in headers:
                    a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
                    for mine, other, sgn in ((a0, a1, 1.0), (a1, a0, -1.0)):
                        if mine.startswith("/World/Tubes/") and not other.startswith("/World/Tubes/"):
                            pts = list(data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data])
                            pts += list(anchors[h.friction_anchors_offset:h.friction_anchors_offset + h.num_friction_anchors_data])
                            for k_, c in enumerate(pts):
                                f = [sgn * 240.0 * v for v in (c.impulse.x, c.impulse.y, c.impulse.z)]
                                if any(f):
                                    FORCE_LOG.write(json.dumps({"t": round(sim_t[0], 3), "on": mine.split("/")[-1], "by": other.split("/")[-1],
                                                                "kind": "normal" if k_ < h.num_contact_data else "friction",
                                                                "pos": [round(float(v), 5) for v in (c.position.x, c.position.y, c.position.z)],
                                                                "force": [round(float(v), 4) for v in f]}) + chr(10))
            if n_upd[0] % 4 == 0:
                f = np.asarray(third.get_current_frame()["rgb"])[..., :3]
                w = np.asarray(wrist.get_current_frame()["rgb"])[..., :3]
                if f.size and w.size:
                    bgr = cv2.cvtColor(f, cv2.COLOR_RGB2BGR)
                    video.write(bgr)
                    panel = np.zeros((540, 1920, 3), np.uint8)
                    panel[:, :960] = cv2.resize(bgr, (960, 540))
                    panel[:, 960:] = cv2.resize(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), (960, 540))
                    cv2.putText(panel, "third-person camera", (12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    cv2.putText(panel, "wrist camera", (972, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    video2.write(panel)

    import os
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools
    FORCE_LOG = open(D / "tube_forces.jsonl", "w") if os.environ.get("LOOP3_FORCE_LOG") else None

    def measured():
        return np.asarray(art.get_joint_positions()).reshape(-1)

    def pose(tool=L3.TOOL, q=None):
        return K.fk((target[J] if q is None else np.asarray(q, float))[None], tool, BASE)[0][0]

    def own_way(q):
        """Does an arm posture stay clear of what the robot knows without looking: the bench top it stands on, and
        itself (the gripper, its camera and the wrist against the arm's own base and upper arm). Spheres on the
        elbow, the wrist and the gripper's body and fingers. Nothing about any object on the bench."""
        fr = K.fk(np.asarray(q, float)[None], None, BASE)[1][0]
        G = fr[6] @ K.GRIPPER
        hand = [(fr[5][:3, 3], 0.045), (fr[6][:3, 3], 0.045)]
        hand += [((G @ np.array([x, y, z, 1.0]))[:3], r) for x, y, z, r in ((-0.115, 0.0, 0.0, 0.045), (-0.115, 0.07, 0.0, 0.028), (-0.115, -0.07, 0.0, 0.028),
                                                                             (-0.12, 0.0, 0.065, 0.035), (-0.045, 0.0, 0.0, 0.020))]
        for p, r in [(fr[3][:3, 3], 0.060), (fr[4][:3, 3], 0.050)] + hand:
            if p[2] - r < L.BENCH_TOP + 0.002:
                return "bench top"
        # the arm's base column (base to shoulder) and its upper arm (shoulder to elbow), as fat line segments
        for a, b, rad, what in ((fr[0][:3, 3], fr[2][:3, 3], 0.065, "arm's own base"), (fr[2][:3, 3], fr[3][:3, 3], 0.055, "arm's own upper arm")):
            ab = b - a
            for p, r in hand:
                u = float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
                if np.linalg.norm(p - (a + u * ab)) < rad + r:
                    return what
        return None

    def blocked():
        """Is the arm staying behind its command? Gives it a moment to catch up first."""
        err = 0.0
        for _ in range(30):
            err = float(np.abs(measured()[J] - target[J]).max())
            if err < BLOCKED_RAD:
                return None
            step()
        return f"the arm is not following its command (largest joint error {err:.3f} rad); it is pressing against something"

    def solve(T, seed):
        seeds = np.clip(seed + rng.normal(0, 0.05, size=(16, 6)) * np.linspace(0, 1, 16)[:, None], K.LO, K.HI)
        sols = K.ik(T, L3.TOOL, BASE, seeds=seeds, iters=60)
        if len(sols) == 0:
            return None
        s = min(sols, key=lambda s: float(np.abs(s - seed).max()))
        return s if float(np.abs(s - seed).max()) < 0.35 else None

    def move(p_goal, R_goal, speed):
        """Straight line (and a steady turn) of the tool point; returns an error string or None."""
        T0 = pose()
        d = np.asarray(p_goal, float) - T0[:3, 3]
        rv = R_to_rotvec(R_goal @ T0[:3, :3].T)
        n = max(1, int(max(np.linalg.norm(d) / 0.0015, np.linalg.norm(rv) / 0.01)))
        per = max(1, int(math.ceil(max(np.linalg.norm(d) / n / max(speed, 1e-3), np.linalg.norm(rv) / n / TURN_RATE) * 60)))
        q = target[J].copy()
        for k in range(1, n + 1):
            T = np.eye(4)
            T[:3, :3] = rotvec_to_R(rv * k / n) @ T0[:3, :3]
            T[:3, 3] = T0[:3, 3] + d * k / n
            s = solve(T, q)
            if s is None:
                return (f"stopped {k - 1} of {n} steps in: the arm cannot continue along this line in its present posture "
                        f"(joint limit or out of reach; smallest room on a joint now {math.degrees(margin(q)):.0f} deg)")
            hit = own_way(s)
            if hit and not own_way(q):
                return f"stopped {k - 1} of {n} steps in: the gripper or wrist would run into the {hit}"
            q = s
            target[J] = q
            step(per)
            why = blocked()
            if why:
                return f"stopped {k} of {n} steps in: {why}"
        return None

    def joints_to(s):
        """Turn the joints steadily to s. The path is checked against the bench top first, nothing else."""
        q0 = target[J].copy()
        if np.any(s < K.LO) or np.any(s > K.HI):
            return "those joint angles are outside the arm's working limits"
        for u in np.linspace(0, 1, 25)[1:]:
            hit = own_way(q0 + (s - q0) * u)
            if hit:
                return "the way there passes through the " + hit
        n = max(20, int(np.abs(s - q0).max() / 0.5 * 60))
        for k in range(1, n + 1):
            u = k / n
            u = u * u * (3 - 2 * u)
            target[J] = q0 + (s - q0) * u
            step()
        return blocked()

    def move_joints(p_goal, R_goal):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_goal, p_goal
        q0 = target[J].copy()
        sols = K.ik(T, L3.TOOL, BASE, n_seeds=128, iters=120, rng=rng)
        if len(sols) == 0:
            return "no joint solution reaches that pose"
        why = "no clear way there"
        for s in sorted(sols, key=lambda s: float(np.abs(s - q0).max()) - 0.5 * margin(s)):
            why = joints_to(s)
            if why is None or "pressing" in why:
                return why
        return "no clear way there by turning the joints steadily: " + why + " (try going by way of a point in between)"

    def state():
        jp = measured()
        q = jp[J]
        T = pose(q=q)
        Cw = K.fk(q[None], K.GRIPPER, BASE)[0][0] @ C
        return {"sim_time_s": round(sim_t[0], 2),
                "arm": {"joints": [round(float(v), 4) for v in q], "tool_point": [round(float(v), 5) for v in T[:3, 3]],
                        "tool_axes_columns": [[round(float(v), 5) for v in row] for row in T[:3, :3]],
                        "least_room_on_a_joint_deg": round(math.degrees(margin(q)), 1),
                        "joints_behind_their_commands_rad": [round(float(v), 4) for v in (target[J] - q)]},
                "gripper": {"between_jaw_faces_mm": round(float(jp[F[0]] + jp[F[1]]) * 1000, 2),
                            "commanded_mm": round(float(target[F[0]] + target[F[1]]) * 1000, 2),
                            # what the gripper's own motor feels: how hard each finger is pushing to reach its command
                            "finger_push_N": [round(float(np.clip((jp[i] - target[i]) * S3.FINGER_K, -L3.FINGER_FORCE, L3.FINGER_FORCE)), 1) for i in F]},
                "cameras": {"W": {"pos": [float(v) for v in Cw[:3, 3]], "R": [[float(v) for v in row] for row in Cw[:3, :3]],
                                  "focal_px": W_FOCAL_PX, "size": list(L3.WRIST_RES)},
                            "T": {**T_POSE, "focal_px": T_FOCAL_PX, "size": list(L3.WRIST_RES)}}}

    def truth():
        row = {"t": round(sim_t[0], 2), "stand_lid_open_deg": round(S2.lid_open_deg(hinge), 1) if hinge else None,
               "stand_lid_latched": hinge["latched"] if hinge else None}
        for name, (path, seat) in free.items():
            p = ls.get_prim_world_pose(path)
            Rm = ls.quat_to_matrix(p[3:7])
            row[name] = {"pos": [float(v) for v in p[:3]], "axis": [float(v) for v in Rm[:, 2]], "tab": [float(v) for v in Rm[:, 0]]}
        return row

    def seated_in_stand(path):
        p = ls.get_prim_world_pose(path)
        z = ls.quat_to_matrix(p[3:7])[:, 2]
        return {"tube_from_stand_seat_mm": round(float(np.linalg.norm(p[:3] - S2.STAND_SEAT)) * 1000, 2),
                "tube_tilt_deg": round(math.degrees(math.acos(float(np.clip(z[2], -1, 1)))), 2)}

    def judge():
        """Private: was the task done?"""
        if largs.task == "unload":           # any tube that started in the rotor now stands in the stand's empty hole
            best = min((seated_in_stand(v[0]) | {"tube": n} for n, v in rotor_tubes.items()), key=lambda r: r["tube_from_stand_seat_mm"])
            best["success"] = bool(best["tube_from_stand_seat_mm"] < 2.0 and best["tube_tilt_deg"] < 5.0)
            return best
        path, seat = free["stand 0"]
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

    # start: gripper pointing straight down, 10 cm above the bench, 0.25 m in front of the arm, jaws 40 mm apart
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)
    T[:3, 3] = (L3.ARM_XY[0], L3.ARM_XY[1] + 0.25, L.BENCH_TOP + 0.10)
    sols = K.ik(T, L3.TOOL, BASE, n_seeds=160, iters=120, rng=np.random.default_rng(5))
    sols = [s for s in sols if own_way(s) is None]
    if not sols:
        raise RuntimeError("start pose: no joint solution")
    target[J] = max(sols, key=margin)
    target[F] = 0.020
    art.set_joint_positions(target.reshape(1, -1))
    step(90)
    with open(PRIV, "a") as f:
        f.write(json.dumps({"seed": largs.seed, "task": largs.task, "stand_origin": L.STAND_ORIGIN.tolist(), "rotor_yaw_deg": L.ROTOR_YAW_DEG, **truth()}) + "\n")

    tasks = {"load": "A capped tube stands in the work stand on the bench. Put it into any free place of the centrifuge's rotor, "
                     "seated all the way down in its bore. The rotor's bores lean: a tube in the rotor has its cap toward the "
                     "rotor's axis and its bottom outward.",
             "unload": "Tubes sit in the centrifuge's rotor. Take one out and stand it upright in the work stand's empty hole, "
                       "all the way down."}
    (D / "task.json").write_text(json.dumps({
        "task": tasks[largs.task],
        "robot": "One Seeed Studio reBot Arm B601-RS (six joints, 0.75 m reach) bolted to the bench top, with its own two-finger "
                 "gripper. The arm's first joint axis stands on the bench at " + f"x = {L3.ARM_XY[0]:.3f}, y = {L3.ARM_XY[1]:.3f}"
                 "; its shoulder is only 145 mm above the bench. With the gripper pointing STRAIGHT DOWN the tool point reaches "
                 "0.12-0.44 m from that axis at 50 mm above the bench, 0.12-0.40 m at 90 mm, only 0.20-0.32 m at 130 mm, and nowhere "
                 "at 170 mm or higher; tilted 30 degrees outward it reaches 0.16-0.52 m up to 210 mm above the bench; tilted 45 degrees "
                 "outward, 0.20-0.60 m up to 250 mm. Joint limits (rad): joint 1 +-2.8, joints 2 and 3 0..3.14, joints 4 and 5 +-1.57, "
                 "joint 6 +-3.14 (0.1 rad is kept clear of each). "
                 "The gripper: two fingers that close along the tool's y axis, their flat jaw faces meeting on the tool axis; "
                 "{\"grip_mm\": g} sets the distance between the jaw faces, 0 to 100 mm; each finger pushes with up to "
                 f"{L3.FINGER_FORCE:.0f} N. The fingers are POINTED: seen along the closing direction a finger is 3.6 mm wide at its very "
                 "end, 8 mm wide 10 mm back and 16 mm wide 22 mm back; across the closing direction it is 3.3 mm thick at its end, "
                 "11.5 mm thick 10 mm back and 12.8 mm thick from 22 mm back. The tool point is on the gripper's axis between the jaw "
                 "faces, 5 mm back from the fingers' ends. Behind the fingers (73 to 157 mm back from their ends) is the gripper's "
                 "body, 184 mm long in the closing direction and 82 mm the other way. The wrist camera hangs off the body on the "
                 "tool's -x side: its lens is 108 mm from the tool axis toward -x and 104 mm back from the tool point, so that side "
                 "of the gripper needs room (keep it turned upward when the gripper works leaning over something). "
                 "A move stops by itself if the arm is pressing on something or cannot continue (joint limit or out of reach); the "
                 "reply says which. A move is refused if it would run the gripper into the bench top or into the arm itself. The "
                 "robot knows nothing about the things on the bench: otherwise a move goes where it is told. "
                 "The wrist has limited turn, so whether a pose can be reached depends on how the gripper is turned about its own "
                 "axis: if a pose is out of reach, the same pose turned a quarter or half turn about the tool's z may not be. "
                 "At the centrifuge the arm can work only the rotor's places on the side of the rotor away from the arm (about 9 of "
                 "the 24), where the bores lean toward it.",
        "cameras": "W: a RealSense D405 colour camera on the gripper's body (the maker's wrist mount), looking along the fingers; the "
                   "fingertips are in the bottom of its picture. T: a fixed third-person camera in front of the robot: beyond the far side "
                   "of the bench, high and to one side, looking back at the arm and the work area (in its picture the arm is "
                   "behind the things on the bench). Each reply's state gives both cameras' poses (x right, y down, z forward in "
                   "the picture), focal length in pixels and picture size.",
        "frames": "Robot frame: x along the bench, y from the bench's front edge into it, z up, metres. Tool axes: z from the wrist "
                  "out through the tool point, y the closing direction.",
        "known_dimensions_mm": {"tube_length": P.TUBE_LENGTH, "tube_body_diameter": P.TUBE_BODY_OD, "tube_rim_diameter": P.TUBE_RIM_OD,
                                "rim_thickness": P.TUBE_RIM_H, "lid_above_rim": P.LID_PLATE_H, "lid_plate_diameter": P.LID_PLATE_OD,
                                "rotor_positions": P.ROTOR_N, "bore_angle_from_vertical_deg": P.ROTOR_ANGLE,
                                "tube_tip_radius_from_rotor_axis": P.ROTOR_MAX_R, "bench_top_height": L.BENCH_TOP * 1000},
        "start": state()}, indent=1))
    print("LOOP3 READY", flush=True)

    k, last = 0, time.time()
    while True:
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
        if cmd.get("op") == "quit":
            break
        try:
            for mv in (cmd.get("moves", []) if cmd.get("op") == "moves" else []):
                err = None
                if "grip_mm" in mv:
                    # the fingers move together and slowly: a squeeze let go in one step throws a 1 g tube
                    g0, g1 = float(target[F[0]]), float(np.clip(mv["grip_mm"], 0.0, 2000 * L3.FINGER_TRAVEL)) / 2000.0
                    n = max(1, int(abs(g1 - g0) / 0.010 * 60) + 30)
                    for i in range(1, n + 1):
                        s = i / n
                        s = s * s * (3 - 2 * s)
                        target[F] = g0 + (g1 - g0) * s
                        step()
                    step(20)
                elif "wait" in mv:
                    step(int(min(float(mv["wait"]), 10.0) * 60))
                elif "q" in mv:
                    err = joints_to(np.asarray(mv["q"], float))
                else:
                    T0 = pose()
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
                        err = move_joints(p, Rg)
                    else:
                        err = move(p, Rg, float(np.clip(mv.get("speed", 0.03), 0.002, 0.10)))
                    step(6)
                reply["results"].append({"move": mv, "ok": err is None, **({"error": err} if err else {})})
                if err:
                    break
        except Exception as ex:
            reply["results"].append({"ok": False, "error": repr(ex)})
        step(2)
        reply["state"] = state()
        for c in cmd.get("cams", ["W", "T"]):
            if c in cams:
                img = np.asarray(cams[c].get_current_frame()["rgb"])[..., :3]
                cv2.imwrite(str(D / f"obs_{k:04d}_{c}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))
        with open(PRIV, "a") as f:
            f.write(json.dumps({"k": k, **truth()}) + "\n")
        with open(D / "joints.jsonl", "a") as f:
            f.write(json.dumps({"k": k, "q": target[J].tolist(), "grip": target[F].tolist()}) + "\n")
        (D / f"out_{k:04d}.tmp").write_text(json.dumps(reply))
        (D / f"out_{k:04d}.tmp").replace(D / f"out_{k:04d}.json")
        k, last = k + 1, time.time()
    step(60)
    res = {"seed": largs.seed, "task": largs.task, "commands": k, "sim_time_s": round(sim_t[0], 1), "events": events, **judge()}
    with open(PRIV, "a") as f:
        f.write(json.dumps({"final": res}) + "\n")
    with open(D.parent / "_private" / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"dir": D.name, **res}) + "\n")
    video.release()
    video2.release()
    print("LOOP3 DONE", json.dumps(res), flush=True)
    app.close()


if __name__ == "__main__":
    main()
