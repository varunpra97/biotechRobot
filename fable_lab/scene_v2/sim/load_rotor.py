"""First skill in scene 2: the right arm takes a closed tube from the work stand and loads it into a rotor bore.

Motion: joint angles from inverse kinematics (robot/fr5_kin.py) all the way, INCLUDING the last centimetres into
the bore; straight segments are followed in 1.5 mm steps. The tube is a free body held only by finger friction and
the rim resting on the finger tops; it is let go with its rim about 6.5 mm above its seat (the finger ends cannot
enter the 11 mm bore), and slides down by its own weight.

Outcome check (physics, not the plan): where the tube's tip ended relative to its seat, and its axis against the
bore's axis.

Usage (.venv-isaac, from the repo root):
    ..\\.venv-isaac\\Scripts\\python.exe fable_lab\\scene_v2\\sim\\load_rotor.py --out ..\\data\\scene_v2\\load_rotor --X -0.45 --Z 1.15 --bore 0
"""
from __future__ import annotations

import json
import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene2 as S2  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402

L, P, K, RC, ls, app = S2.L, S2.P, S2.K, S2.RC, S2.ls, S2.app
MM = 0.001
args = S2.args
if args.bore is None:
    args.bore = 0
STROKE = S2.make_robot_urdf.FINGER_STROKE
FINGER_END = P.FINGER_PAD_H * MM / 2                              # the finger ends are this far beyond the gripping point (pad middle)
GRIP_BELOW_RIM_TOP = P.TUBE_RIM_H * MM + 0.0002 + FINGER_END     # pads right under the rim: the rim rests on the pad tops


def main():
    import cv2
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    free = S2.build_bench()
    root = S2.add_robot(S2.REPO.parent / "data" / "scene_v2" / "robot")
    e, ax, xr = L.rotor_bore(args.bore)
    c = L.ROTOR_ORIGIN

    def aim(name, eye, target, res=(960, 720), focal=24.0):
        rep.create.camera(position=tuple(eye), look_at=tuple(target), name=name, focal_length=focal)
        path = f"/Replicator/{name}_Xform/{name}"
        UsdGeom.Camera(stage_utils.get_current_stage().GetPrimAtPath(path)).GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
        cam = Camera(path, resolution=res)
        cam.initialize()
        return cam

    cam = aim("wide", (0.75, -1.25, 1.75), (-0.25, 0.18, 1.02), focal=22.0)
    close = aim("close", (c[0] + 0.16, c[1] - 0.30, c[2] + 0.40), (c[0] + 0.02, c[1], c[2]), focal=28.0)
    frames = []

    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    idx = {n: names.index(n) for n in names}
    R_idx = [idx[f"R_j{k}"] for k in range(1, 7)]
    L_idx = [idx[f"L_j{k}"] for k in range(1, 7)]
    base_R = L.arm_base(1, args.X, args.Z, args.mount)
    base_L = L.arm_base(-1, args.X, args.Z, args.mount)
    rng = np.random.default_rng(0)
    target = np.zeros(len(names))
    target[idx["rail_x"]], target[idx["lift_z"]] = args.X, args.Z - L.LIFT_Z[0]
    n_upd = [0]

    def step(n=1, record=True):
        for _ in range(n):
            art.set_joint_position_targets(target.reshape(1, -1))
            app.update()
            n_upd[0] += 1
            if record and n_upd[0] % 4 == 0:
                a = np.asarray(cam.get_current_frame()["rgb"])[..., :3]
                b = np.asarray(close.get_current_frame()["rgb"])[..., :3]
                if a.size and b.size:
                    frames.append(np.concatenate([a, b], axis=1))

    def solve(T, seed):
        seeds = np.clip(seed + rng.normal(0, 0.05, size=(16, 6)) * np.linspace(0, 1, 16)[:, None], K.LO, K.HI)
        sols = K.ik(T, RC.TOOL, base_R, seeds=seeds, iters=60)
        if len(sols) == 0:
            raise RuntimeError("no joint solution next to the current one")
        return sols[np.argmin(np.abs(sols - seed).max(axis=1))]

    def tcp():
        return K.fk(target[R_idx][None], RC.TOOL, base_R)[0][0]

    def move_joint(q, seconds):
        q0 = target[R_idx].copy()
        n = max(2, int(seconds * 60))
        for k in range(1, n + 1):
            s = k / n
            s = s * s * (3 - 2 * s)
            target[R_idx] = q0 + s * (q - q0)
            step()

    def move_line(p_goal, speed=0.03):
        T0 = tcp()
        d = np.asarray(p_goal) - T0[:3, 3]
        n = max(1, int(np.linalg.norm(d) / 0.0015))
        per = max(1, int(round(0.0015 / speed * 60)))
        q = target[R_idx].copy()
        for k in range(1, n + 1):
            T = T0.copy()
            T[:3, 3] = T0[:3, 3] + d * k / n
            q = solve(T, q)
            target[R_idx] = q
            step(per)

    def fingers(v, seconds=0.6):
        target[idx["R_finger_a"]] = target[idx["R_finger_b"]] = v
        step(int(seconds * 60))

    def measured(names_):
        jp = np.asarray(art.get_joint_positions()).reshape(-1)
        return [float(jp[idx[n]]) for n in names_]

    def tube_state(path, seat, axis):
        p = ls.get_prim_world_pose(path)
        z = ls.quat_to_matrix(p[3:7])[:, 2]
        return {"tip_from_seat_mm": round(float(np.linalg.norm(p[:3] - seat)) * 1000, 2),
                "along_axis_mm": round(float((p[:3] - seat) @ axis) * 1000, 2),
                "axis_error_deg": round(math.degrees(math.acos(float(np.clip(z @ axis, -1, 1)))), 2)}

    report = {"bore": args.bore, "X": args.X, "Z": args.Z, "steps": []}

    def note(name, **kw):
        report["steps"].append({"step": name, **kw})
        print("STEP", name, json.dumps(kw), flush=True)

    tube_path, stand_seat = free["stand 0"]
    top = L.stand_nest(0)
    bore_seat = e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM
    try:
        # start poses: left arm parked over the bench, right arm above the stand
        park = RC.frame((0, 0, -1), (1, 0, 0), (args.X - 0.30, 0.10, L.BENCH_TOP + 0.45))
        qL, why = RC.reachable(park, base_L, args.X, args.Z, rng)
        if qL is None:
            raise RuntimeError(f"left arm cannot park: {why}")
        grasp_p = top - np.array([0, 0, GRIP_BELOW_RIM_TOP])
        T_pre = RC.frame((0, 0, -1), (1, 0, 0), grasp_p + (0, 0, 0.08))
        q, why = RC.reachable(T_pre, base_R, args.X, args.Z, rng)
        if q is None:
            raise RuntimeError(f"right arm cannot reach above the stand: {why}")
        target[L_idx], target[R_idx] = qL, q
        art.set_joint_positions(target.reshape(1, -1))
        step(60)
        note("settled", stand_tube=tube_state(tube_path, stand_seat, np.array([0, 0, 1.0])))

        move_line(grasp_p, speed=0.04)
        fingers(STROKE)
        gap = measured(["R_finger_a", "R_finger_b"])
        note("closed on the tube", finger_travel_mm=[round(v * 1000, 2) for v in gap], expected_mm=round((STROKE - P.TUBE_BODY_OD * MM / 2) * 1000, 2))
        move_line(grasp_p + (0, 0, 0.10), speed=0.04)
        note("lifted", tube_tip_above_stand_seat_mm=round(float(ls.get_prim_world_pose(tube_path)[2] - stand_seat[2]) * 1000, 1))

        # over the centrifuge, tool along the bore axis
        release_p = e + (0.0065 - 0.0002 - FINGER_END) * ax  # rim underside 6.5 mm above its seat, finger ends 1.3 mm off the face
        choice = None
        for sgn in (1.0, -1.0):
            T_hi = RC.frame(-ax, sgn * xr, release_p + 0.17 * ax)
            qh, why = RC.reachable(T_hi, base_R, args.X, args.Z, rng)
            if qh is not None and (choice is None or np.abs(qh - target[R_idx]).max() < np.abs(choice - target[R_idx]).max()):
                choice = qh
        if choice is None:
            raise RuntimeError(f"right arm cannot reach above bore {args.bore}: {why}")
        move_joint(choice, 4.0)
        held = tube_state(tube_path, tcp()[:3, 3] + tcp()[:3, 2] * 0.0, ax)
        note("above the bore", tube_axis_vs_bore_deg=held["axis_error_deg"])
        move_line(release_p + 0.03 * ax, speed=0.05)
        move_line(release_p, speed=0.01)
        note("at release", tube=tube_state(tube_path, bore_seat, ax))
        fingers(0.0, 0.8)
        step(45)
        note("released", tube=tube_state(tube_path, bore_seat, ax))
        move_line(release_p + 0.05 * ax, speed=0.04)
        note("fingers withdrawn", tube=tube_state(tube_path, bore_seat, ax))
        # No press on the lid: in the second run the tube had slid home by itself (0.25 mm from its seat), and
        # pressing it with the closed fingers threw the 1 g tube out of the bore.
        move_line(release_p + 0.12 * ax, speed=0.05)
        step(60)
        final = tube_state(tube_path, bore_seat, ax)
        report["final"] = final
        report["success"] = bool(final["tip_from_seat_mm"] < 0.6 and final["axis_error_deg"] < 1.5)
    except Exception as ex:                                  # report what happened, then still save the video
        report["error"] = repr(ex)
        report["success"] = False
        report["final"] = tube_state(tube_path, bore_seat, ax)
    if frames:
        h, w = frames[0].shape[:2]
        vw = cv2.VideoWriter(str(out / "load_rotor.mp4"), cv2.VideoWriter_fourcc(*"mp4v"), 15, (w, h))
        for f in frames:
            vw.write(cv2.cvtColor(f, cv2.COLOR_RGB2BGR))
        vw.release()
        cv2.imwrite(str(out / "load_rotor_last.png"), cv2.cvtColor(frames[-1], cv2.COLOR_RGB2BGR))
    (out / "load_rotor.json").write_text(json.dumps(report, indent=1))
    print("LOAD_ROTOR", json.dumps({k: report[k] for k in ("bore", "success", "final") if k in report} | {"error": report.get("error")}), flush=True)
    app.close()


if __name__ == "__main__":
    main()
