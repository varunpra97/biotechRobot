"""The two-arm cell-culture scene, driven one command at a time from outside by ONE program for BOTH arms.

Two Seeed Studio reBot Arm B601-RS arms face each other on the bench (layout5.py), each with its own gripper and a
RealSense D405 on its wrist. A driver writes cmd_NNNN.json into the episode folder; this program carries it out and
writes out_NNNN.json (what was done, both arms' own state, both cameras' poses) and four pictures:
obs_NNNN_LW.png / obs_NNNN_RW.png (colour, arm L's and arm R's wrist camera) and obs_NNNN_LD.png / obs_NNNN_RD.png
(their depth, as a D405 would report it: onecam/depthsim.py). There is NO other camera anywhere in the scene: not for
a driver, not for a video (the user, 2026-11-25). The video in <episodes>/_videos shows the two wrist cameras' own
pictures side by side. Nothing about where any object is, or what state it is in, is told to a driver: that goes only
to <episodes>/_private/<episode>.jsonl, for scoring.

    {"op": "look"}
    {"op": "moves", "moves": [...]}                  moves run in order and stop at the first that fails
        every move of an arm names it: "arm": "L" or "R"
        {"arm": "L", "to": [x, y, z]}                 tool point to a place, along a straight line
        {"arm": "L", "d": [dx, dy, dz], "frame": "world" | "tool"}      a step
            with either "rot": [[..],[..],[..]]       target orientation, the tool's x, y, z axes as COLUMNS
                     or "turn_tool": [rx, ry, rz]     a turn, rotation vector in the tool's own frame (rad)
            "speed": m/s (default 0.03); "joints": true   go there by turning the joints steadily (free space only)
        {"arm": "L", "q": [six joint angles]}         straight to those joint angles
        {"arm": "L", "grip_mm": g}                    distance between that gripper's jaw faces, 0 .. 100
        {"both": {"L": {"to" / "d" ...}, "R": {...}}}  both arms move at the same time, each along its own straight line,
                                                      starting and ending together ("speed" beside "both")
        {"pump_ml": v}                                the pipette controller's pump: draw up or let out until the pipette
                                                      holds v ml by the pump's own count (2 ml/s)
        {"wait": seconds}
    {"op": "quit"}

Tasks (one primitive each, from a prepared start): incubator, uncap_flask, tilt_flask, attach_pipette,
pipette_transfer, open_tube.

    ../.venv-isaac/Scripts/python.exe fable_lab/twoarm/server.py --out ../data/twoarm/<task>/episodes/<name> --seed 1 --task uncap_flask
"""
from __future__ import annotations

import argparse
import json
import math
import os
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--task", required=True)
ap.add_argument("--idle_s", type=float, default=3600.0)
largs, _ = ap.parse_known_args()

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
sys.path.insert(0, str(HERE.parent / "onecam"))
import scene5 as S5  # noqa: E402  (starts the simulator; reads --out)

import numpy as np  # noqa: E402
import depthsim as DS  # noqa: E402
import tasks5  # noqa: E402

S3, S2, L, L3, L5, P, PT, K, ls, app, args = S5.S3, S5.S2, S5.L, S5.L3, S5.L5, S5.P, S5.PT, S5.K, S5.ls, S5.app, S5.args
MM = 0.001
CAMERA = os.environ.get("ONECAM_CAMERA", "d405")
BLOCKED_RAD = 0.012         # rad: a joint that stays this far behind its command means the arm is pressing on something
TURN_RATE = 0.35            # rad/s: fastest turn of a tool
ARMS = ("L", "R")
TOP = L5.BENCH_TOP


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


class Arm:
    def __init__(self, name, root, links, wrist, C):
        from isaacsim.core.prims import Articulation
        self.name, self.links, self.wrist, self.C = name, links, wrist, C
        self.art = Articulation(root)
        names = list(self.art.dof_names)
        self.J = [names.index(n) for n in S3.ARM_JOINTS]
        self.F = [names.index(n) for n in S3.FINGER_JOINTS]
        self.target = np.zeros(len(names))
        self.BASE = L5.arm_base(name)

    def measured(self):
        return np.asarray(self.art.get_joint_positions()).reshape(-1)

    def pose(self, q=None):
        return K.fk((self.target[self.J] if q is None else np.asarray(q, float))[None], L3.TOOL, self.BASE)[0][0]

    def spheres(self, q):
        """What this arm takes up, as balls: (elbow and forearm, hand). Used for the bench, the arm itself and the other arm."""
        fr = K.fk(np.asarray(q, float)[None], None, self.BASE)[1][0]
        G = fr[6] @ K.GRIPPER
        hand = [(fr[5][:3, 3], 0.045), (fr[6][:3, 3], 0.045)]
        hand += [((G @ np.array([x, y, z, 1.0]))[:3], r) for x, y, z, r in ((-0.115, 0.0, 0.0, 0.045), (-0.115, 0.07, 0.0, 0.028), (-0.115, -0.07, 0.0, 0.028),
                                                                             (-0.12, 0.0, 0.065, 0.035), (-0.045, 0.0, 0.0, 0.020))]
        return fr, [(fr[3][:3, 3], 0.060), (fr[4][:3, 3], 0.050)], hand

    def own_way(self, q):
        """Does a posture stay clear of what the robot knows without looking: the bench top it stands on and the arm itself."""
        fr, fore, hand = self.spheres(q)
        for p, r in fore + hand:
            if p[2] - r < TOP + 0.002:
                return "bench top"
        for a, b, rad, what in ((fr[0][:3, 3], fr[2][:3, 3], 0.065, "arm's own base"), (fr[2][:3, 3], fr[3][:3, 3], 0.055, "arm's own upper arm")):
            ab = b - a
            for p, r in hand:
                u = float(np.clip((p - a) @ ab / (ab @ ab), 0.0, 1.0))
                if np.linalg.norm(p - (a + u * ab)) < rad + r:
                    return what
        return None


def arms_clash(A, qa, B, qb):
    """Would the two arms run into each other in these postures? (the robot knows both its arms)"""
    fa, forea, handa = A.spheres(qa)
    fb, foreb, handb = B.spheres(qb)
    for p, r in forea + handa:
        for q, s in foreb + handb:
            if np.linalg.norm(p - q) < r + s - 0.004:
                return True
    return False


def main():
    import cv2
    import omni.timeline

    if largs.task not in S5.TASKS:
        raise SystemExit(f"task must be one of {S5.TASKS}")
    D = Path(args.out)
    D.mkdir(parents=True, exist_ok=True)
    for sub in ("_private", "_videos"):
        (D.parent / sub).mkdir(exist_ok=True)
    PRIV = D.parent / "_private" / (D.name + ".jsonl")
    rng = np.random.default_rng(largs.seed)
    M, robots = S5.build(largs.task, rng, seed=largs.seed)
    W_FOCAL_PX = L5.WRIST_RES[0] / 2 / math.tan(math.radians(DS.CAMERAS[CAMERA]["hfov_deg"] / 2))
    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    A = {n: Arm(n, *robots[n]) for n in ARMS}
    M.hands = {n: [A[n].links[k] for k in ("gripper_left", "gripper_right")] for n in ARMS}
    video = cv2.VideoWriter(str(D.parent / "_videos" / f"{D.name}_wrist_views.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (1920, 540))
    n_upd, sim_t = [0], [0.0]
    plunger = [0.0]                                             # what the pump's motor has been told, ml (not what is in the pipette)
    drng = np.random.default_rng(largs.seed + 77)

    def step(n=1):
        for _ in range(n):
            for a in A.values():
                a.art.set_joint_position_targets(a.target.reshape(1, -1))
            app.update()
            M.update(1.0 / 60.0)
            n_upd[0] += 1
            sim_t[0] += 1.0 / 60.0
            if n_upd[0] % 4 == 0:
                ws = [np.asarray(A[n].wrist.get_current_frame()["rgb"])[..., :3] for n in ARMS]
                if all(w.size for w in ws):
                    panel = np.zeros((540, 1920, 3), np.uint8)
                    for i, (n, w) in enumerate(zip(ARMS, ws)):
                        panel[:, i * 960:(i + 1) * 960] = cv2.resize(cv2.cvtColor(w, cv2.COLOR_RGB2BGR), (960, 540))
                        cv2.putText(panel, f"arm {n} wrist camera", (i * 960 + 12, 26), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2)
                    video.write(panel)

    def other(a):
        return A["R" if a.name == "L" else "L"]

    def blocked(arms):
        """Is an arm staying behind its command? Gives it a moment to catch up first."""
        err, who = 0.0, None
        for _ in range(30):
            err, who = max((float(np.abs(a.measured()[a.J] - a.target[a.J]).max()), a.name) for a in arms)
            if err < BLOCKED_RAD:
                return None
            step()
        return f"arm {who} is not following its command (largest joint error {err:.3f} rad); it is pressing against something"

    def solve(a, T, seed):
        seeds = np.clip(seed + rng.normal(0, 0.05, size=(16, 6)) * np.linspace(0, 1, 16)[:, None], K.LO, K.HI)
        sols = K.ik(T, L3.TOOL, a.BASE, seeds=seeds, iters=60)
        if len(sols) == 0:
            return None
        s = min(sols, key=lambda s: float(np.abs(s - seed).max()))
        return s if float(np.abs(s - seed).max()) < 0.35 else None

    def move(goals, speed):
        """Straight lines (and steady turns) of one or both tool points, together. goals: {arm name: (p, R)}."""
        arms = [A[n] for n in goals]
        T0 = {a.name: a.pose() for a in arms}
        d = {n: np.asarray(goals[n][0], float) - T0[n][:3, 3] for n in goals}
        rv = {n: R_to_rotvec(goals[n][1] @ T0[n][:3, :3].T) for n in goals}
        n = max(1, int(max(max(np.linalg.norm(d[k]) / 0.0015, np.linalg.norm(rv[k]) / 0.01) for k in goals)))
        per = max(1, int(math.ceil(max(max(np.linalg.norm(d[k]) / n / max(speed, 1e-3), np.linalg.norm(rv[k]) / n / TURN_RATE) for k in goals) * 60)))
        q = {a.name: a.target[a.J].copy() for a in arms}
        for k in range(1, n + 1):
            new = {}
            for a in arms:
                T = np.eye(4)
                T[:3, :3] = rotvec_to_R(rv[a.name] * k / n) @ T0[a.name][:3, :3]
                T[:3, 3] = T0[a.name][:3, 3] + d[a.name] * k / n
                s = solve(a, T, q[a.name])
                if s is None:
                    return (f"stopped {k - 1} of {n} steps in: arm {a.name} cannot continue along this line in its present posture "
                            f"(joint limit or out of reach; smallest room on a joint now {math.degrees(margin(q[a.name])):.0f} deg)")
                hit = a.own_way(s)
                if hit and not a.own_way(q[a.name]):
                    return f"stopped {k - 1} of {n} steps in: arm {a.name}'s gripper or wrist would run into the {hit}"
                new[a.name] = s
            for a in arms:
                b = other(a)
                qb = new.get(b.name, b.target[b.J])
                if arms_clash(a, new[a.name], b, qb) and not arms_clash(a, q[a.name], b, q.get(b.name, b.target[b.J])):
                    return f"stopped {k - 1} of {n} steps in: the two arms would run into each other"
            for a in arms:
                q[a.name] = new[a.name]
                a.target[a.J] = new[a.name]
            step(per)
            why = blocked(arms)
            if why:
                return f"stopped {k} of {n} steps in: {why}"
        return None

    def joints_to(a, s):
        """Turn one arm's joints steadily to s. The way is checked against the bench top, the arm itself and the other arm."""
        q0 = a.target[a.J].copy()
        if np.any(s < K.LO) or np.any(s > K.HI):
            return "those joint angles are outside the arm's working limits"
        b = other(a)
        for u in np.linspace(0, 1, 25)[1:]:
            qi = q0 + (s - q0) * u
            hit = a.own_way(qi)
            if hit:
                return "the way there passes through the " + hit
            if arms_clash(a, qi, b, b.target[b.J]):
                return "the way there passes through the other arm"
        n = max(20, int(np.abs(s - q0).max() / 0.5 * 60))
        for k in range(1, n + 1):
            u = k / n
            u = u * u * (3 - 2 * u)
            a.target[a.J] = q0 + (s - q0) * u
            step()
        return blocked([a])

    def move_joints(a, p_goal, R_goal):
        T = np.eye(4)
        T[:3, :3], T[:3, 3] = R_goal, p_goal
        q0 = a.target[a.J].copy()
        sols = K.ik(T, L3.TOOL, a.BASE, n_seeds=128, iters=120, rng=rng)
        if len(sols) == 0:
            return "no joint solution reaches that pose"
        why = "no clear way there"
        for s in sorted(sols, key=lambda s: float(np.abs(s - q0).max()) - 0.5 * margin(s)):
            why = joints_to(a, s)
            if why is None or "pressing" in why:
                return why
        return "no clear way there by turning the joints steadily: " + why + " (try going by way of a point in between)"

    def goal_of(a, mv):
        T0 = a.pose()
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
        return p, Rg

    def arm_state(a):
        jp = a.measured()
        q = jp[a.J]
        T = a.pose(q=q)
        return {"joints": [round(float(v), 4) for v in q], "tool_point": [round(float(v), 5) for v in T[:3, 3]],
                "tool_axes_columns": [[round(float(v), 5) for v in row] for row in T[:3, :3]],
                "least_room_on_a_joint_deg": round(math.degrees(margin(q)), 1),
                "joints_behind_their_commands_rad": [round(float(v), 4) for v in (a.target[a.J] - q)],
                "gripper": {"between_jaw_faces_mm": round(float(jp[a.F[0]] + jp[a.F[1]]) * 1000, 2),
                            "commanded_mm": round(float(a.target[a.F[0]] + a.target[a.F[1]]) * 1000, 2),
                            "finger_push_N": [round(float(np.clip((jp[i] - a.target[i]) * S3.FINGER_K, -L3.FINGER_FORCE, L3.FINGER_FORCE)), 1) for i in a.F]}}

    def cam_state(a):
        Cw = K.fk(a.measured()[a.J][None], K.GRIPPER, a.BASE)[0][0] @ a.C
        return {"pos": [float(v) for v in Cw[:3, 3]], "R": [[float(v) for v in row] for row in Cw[:3, :3]], "focal_px": W_FOCAL_PX,
                "size": list(L5.WRIST_RES), "depth": DS.describe(CAMERA, W_FOCAL_PX)}

    def state():
        return {"sim_time_s": round(sim_t[0], 2), "arms": {n: arm_state(A[n]) for n in ARMS}, "pump": {"plunger_ml": round(plunger[0], 3)},
                "cameras": {n + "W": cam_state(A[n]) for n in ARMS}}

    def truth():
        row = M.truth()
        for n in ARMS:
            T = A[n].pose(q=A[n].measured()[A[n].J])
            row["arm_" + n] = {"tool": T[:3, 3].round(5).tolist(), "tool_z": T[:3, 2].round(4).tolist()}
        return row

    # start: each gripper tilted 30 degrees outward from straight down (its camera on top, looking down and ahead at the
    # work zone), tool point 0.22 m out along its arm's zero direction and 0.16 m above the bench, jaws 40 mm apart
    for a in A.values():
        o, t = a.BASE[:3, 0], math.radians(30.0)
        T = np.eye(4)
        T[:3, 2] = o * math.sin(t) - np.array([0, 0, 1.0]) * math.cos(t)
        T[:3, 0] = -o * math.cos(t) - np.array([0, 0, 1.0]) * math.sin(t)
        T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
        T[:3, 3] = a.BASE[:3, 3] + o * 0.22 + np.array([0, 0, 0.16])
        sols = [s for s in K.ik(T, L3.TOOL, a.BASE, n_seeds=160, iters=120, rng=np.random.default_rng(5)) if a.own_way(s) is None]
        if not sols:
            raise RuntimeError(f"start pose of arm {a.name}: no joint solution")
        a.target[a.J] = max(sols, key=margin)
        a.target[a.F] = 0.020
        a.art.set_joint_positions(a.target.reshape(1, -1))
    if os.environ.get("TWOARM_KEEPER_DOOR"):                     # a keeper's check only: the outer door starts open
        M.preset_door(float(os.environ["TWOARM_KEEPER_DOOR"]))
        step(240)
    step(120)
    with open(PRIV, "a") as f:
        f.write(json.dumps({"seed": largs.seed, "task": largs.task, "events_at_start": list(M.events), **truth()}) + "\n")
    start_events = len(M.events)

    (D / "task.json").write_text(json.dumps(tasks5.task_json(largs.task, L5, PT, P, state(), DS.describe(CAMERA, W_FOCAL_PX)), indent=1))
    print("TWOARM READY", flush=True)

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
                if "wait" in mv:
                    step(int(min(float(mv["wait"]), 10.0) * 60))
                elif "pump_ml" in mv:
                    v = float(np.clip(mv["pump_ml"], 0.0, PT.PIPETTE["capacity_ml"]))
                    n = int(abs(v - plunger[0]) / L5.PUMP_ML_S * 60) + 1
                    M.pump(ml=M.pip["vol_ul"] / 1000.0 + (v - plunger[0]))      # the motor turns that much; what comes in or out is the liquid's business
                    plunger[0] = v
                    step(n + 20)
                elif "both" in mv:
                    b = mv["both"]
                    if set(b) != set(ARMS) or any(("to" not in b[n] and "d" not in b[n]) for n in ARMS):
                        err = "'both' needs a 'to' or 'd' move for each of L and R"
                    else:
                        err = move({n: goal_of(A[n], b[n]) for n in ARMS}, float(np.clip(mv.get("speed", 0.03), 0.002, 0.10)))
                        step(6)
                elif mv.get("arm") not in A:
                    err = "this move names no arm: add \"arm\": \"L\" or \"R\""
                else:
                    a = A[mv["arm"]]
                    if "grip_mm" in mv:
                        g0, g1 = float(a.target[a.F[0]]), float(np.clip(mv["grip_mm"], 0.0, 2000 * L3.FINGER_TRAVEL)) / 2000.0
                        n = max(1, int(abs(g1 - g0) / 0.010 * 60) + 30)
                        for i in range(1, n + 1):
                            s = i / n
                            s = s * s * (3 - 2 * s)
                            a.target[a.F] = g0 + (g1 - g0) * s
                            step()
                        step(20)
                    elif "q" in mv:
                        err = joints_to(a, np.asarray(mv["q"], float))
                    else:
                        p, Rg = goal_of(a, mv)
                        if mv.get("joints"):
                            err = move_joints(a, p, Rg)
                        else:
                            err = move({a.name: (p, Rg)}, float(np.clip(mv.get("speed", 0.03), 0.002, 0.10)))
                        step(6)
                reply["results"].append({"move": mv, "ok": err is None, **({"error": err} if err else {})})
                if err:
                    break
        except Exception as ex:
            reply["results"].append({"ok": False, "error": repr(ex)})
        step(2)
        reply["state"] = state()
        for n in ARMS:
            fr = A[n].wrist.get_current_frame()
            cv2.imwrite(str(D / f"obs_{k:04d}_{n}W.png"), cv2.cvtColor(np.asarray(fr["rgb"])[..., :3], cv2.COLOR_RGB2BGR))
            cv2.imwrite(str(D / f"obs_{k:04d}_{n}D.png"), DS.sense(np.asarray(fr["distance_to_image_plane"]), W_FOCAL_PX, CAMERA, drng))
        with open(PRIV, "a") as f:
            f.write(json.dumps({"k": k, "events": M.events[start_events:], **truth()}) + "\n")
        with open(D / "joints.jsonl", "a") as f:
            f.write(json.dumps({"k": k, **{n: {"q": A[n].target[A[n].J].tolist(), "grip": A[n].target[A[n].F].tolist()} for n in ARMS}}) + "\n")
        (D / f"out_{k:04d}.tmp").write_text(json.dumps(reply))
        (D / f"out_{k:04d}.tmp").replace(D / f"out_{k:04d}.json")
        k, last = k + 1, time.time()
    step(60)
    res = {"seed": largs.seed, "commands": k, "sim_time_s": round(sim_t[0], 1), "events": M.events, **M.judge()}
    with open(PRIV, "a") as f:
        f.write(json.dumps({"final": res}) + "\n")
    with open(D.parent / "_private" / "episodes.jsonl", "a") as f:
        f.write(json.dumps({"dir": D.name, **res}) + "\n")
    video.release()
    print("TWOARM DONE", json.dumps(res), flush=True)
    app.close()


if __name__ == "__main__":
    main()
