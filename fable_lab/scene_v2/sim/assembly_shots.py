"""Pictures of the robot assembly as it stands: rail, carriage, lifting column, torso block, two Fairino FR5 arms
mounted on the torso's two opposite sides, tube gripper on the right wrist, lid tool on the left wrist, one camera
on each wrist. Front view (labelled), three-quarter view and top view.

Usage (.venv-isaac, from the repo root):
    ..\\.venv-isaac\\Scripts\\python.exe fable_lab\\scene_v2\\sim\\assembly_shots.py --out fable_lab\\scene_v2\\previews\\sim --X 0.35 --Z 1.25
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene2 as S2  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402

L, P, K, RC, ls, app, args = S2.L, S2.P, S2.K, S2.RC, S2.ls, S2.app, S2.args
RES = (1600, 1200)


def main():
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from pxr import Gf, UsdGeom
    import isaacsim.core.experimental.utils.stage as stage_utils
    from PIL import Image, ImageDraw, ImageFont

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    S2.build_bench()
    root = S2.add_robot(S2.REPO.parent / "data" / "scene_v2" / "robot")
    wrist = S2.add_wrist_cameras()
    X, Z = args.X, args.Z
    views = {"front": ((X, 1.75, 1.55), (X, -0.30, 1.05), 22.0),
             "three_quarter": ((X + 1.15, 0.95, 1.95), (X - 0.05, -0.25, 1.05), 22.0),
             "top": ((X, -0.20, 3.3), (X, -0.199, 1.0), 26.0)}
    cams = {}
    for name, (eye, look, focal) in views.items():
        rep.create.camera(position=tuple(eye), look_at=tuple(look), name=name, focal_length=focal)
        path = f"/Replicator/{name}_Xform/{name}"
        UsdGeom.Camera(stage_utils.get_current_stage().GetPrimAtPath(path)).GetClippingRangeAttr().Set(Gf.Vec2f(0.01, 1000.0))
        cams[name] = Camera(path, resolution=RES)
        cams[name].initialize()

    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    q = np.zeros(len(names))
    q[names.index("rail_x")], q[names.index("lift_z")] = X, Z - L.LIFT_Z[0]
    import clearance as CL
    tips, cands = {}, {}
    for arm, side in (("R", 1), ("L", -1)):
        base = L.arm_base(side, X, Z, args.mount)
        T = RC.frame((0, 0, -1), (1, 0, 0), ((0.03, 0.16, L.BENCH_TOP + 0.20) if side > 0 else (-0.30, 0.14, L.BENCH_TOP + 0.26)))
        sols = K.ik(T, RC.TOOL, base, n_seeds=200, iters=120, rng=np.random.default_rng(3))
        fr = K.fk(sols, RC.TOOL, base)[1]

        def posture(s, base=base, side=side):
            elbow = K.fk(s[None], RC.TOOL, base)[1][0, 2, :3, 3]
            return float(np.minimum(s - K.LO, K.HI - s).min()) + 2.0 * (elbow[2] - base[2, 3]) + 2.0 * side * (elbow[0] - base[0, 3])

        cands[arm] = sorted([s for s, f in zip(sols, fr) if RC.clear(f, X, Z) is None], key=posture, reverse=True)
        tips[arm] = T[:3, 3]
    # the pair of joint solutions with the widest gap between the two arms; never less than 60 mm
    pair = max(((a, b) for a in cands["R"][:8] for b in cands["L"][:8]), key=lambda ab: CL.arm_to_arm(ab[0], ab[1], X, Z, args.mount)[0])
    if CL.arm_to_arm(pair[0], pair[1], X, Z, args.mount)[0] < 0.06:
        raise RuntimeError("no pair of arm postures keeps the arms 60 mm apart for these tool positions")
    for arm, side, best in (("R", 1, pair[0]), ("L", -1, pair[1])):
        base = L.arm_base(side, X, Z, args.mount)
        for k in range(6):
            q[names.index(f"{arm}_j{k + 1}")] = best[k]
        tips[arm + "_q"] = best
        tips[arm + "_elbow"] = K.fk(best[None], RC.TOOL, base)[1][0, 2, :3, 3]
    HANDS = bool(L.HAND_ARMS)
    if HANDS:                   # thumb and index a little short of their pinch, the other two fingers half curled
        HK = __import__("hand_xela" if L.HAND_MODEL == "xela" else "hand_kin")
        for arm in L.HAND_ARMS:
            for f, qf in (("index", np.array(L.HAND_PINCH_Q["index"]) * (0.8, 1, 0.8, 0.8)), ("thumb", np.array(L.HAND_PINCH_Q["thumb"]) * (0.85, 1, 0.8, 0.8)),
                          ("middle", (0.5, 0, 0.3, 0.3)), ("ring", (0.5, 0, 0.3, 0.3))):
                for n, a in zip(HK.FINGERS[f], qf):
                    q[names.index(f"{arm}_h{n}")] = a
    art.set_joint_positions(q.reshape(1, -1))
    art.set_joint_position_targets(q.reshape(1, -1))
    for _ in range(60):
        app.update()
    if HANDS:
        for tag, cam in wrist.items():
            Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3]).save(str(out / f"wrist_{tag}_hand.png"))

    LAB = {"front": [("torso block: the arms bolt to its two opposite sides", (X, L.RAIL_Y, Z + 0.10)),
                     ("lifting column (height adjustable)", (X, L.RAIL_Y, Z - 0.30)),
                     ("right arm: Fairino FR5", tips["R_elbow"]), ("left arm: Fairino FR5", tips["L_elbow"]),
                     ("LEAP Hand (16 joints)" if L.has_hand("R") else "tube gripper with slim fingers", tips["R"] + (0, 0, 0.04)), ("wrist camera", tips["R"] + (0, 0.07, 0.12)),
                     ("LEAP Hand (16 joints): the working hand" if L.has_hand("L") else "lid tool: suction cup and hook", tips["L"] + (0, 0, 0.04)), ("wrist camera", tips["L"] + (0, 0.07, 0.12))],
           "three_quarter": [("carriage: slides along the rail beside the bench", (X + 0.20, L.RAIL_Y, 0.25)),
                             ("lifting column", (X, L.RAIL_Y, 0.80)), ("torso block", (X, L.RAIL_Y + 0.09, Z))]}
    try:
        font = ImageFont.truetype("arial.ttf", 26)
    except Exception:
        font = ImageFont.load_default()
    for name, cam in cams.items():
        img = Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3])
        img.save(str(out / f"assembly_{name}.png"))
        if name not in LAB:
            continue
        eye, look, focal = np.array(views[name][0], float), np.array(views[name][1], float), views[name][2]
        fwd = (look - eye) / np.linalg.norm(look - eye)
        right = np.cross(fwd, [0, 0, 1.0])
        right /= np.linalg.norm(right)
        down = np.cross(fwd, right)
        fpx = focal / 20.955 * RES[0]
        d = ImageDraw.Draw(img)
        rows = []
        for text, pt in LAB[name]:
            c = np.array([right @ (pt - eye), down @ (pt - eye), fwd @ (pt - eye)])
            rows.append([text, RES[0] / 2 + fpx * c[0] / c[2], RES[1] / 2 + fpx * c[1] / c[2]])
        for left_side in (True, False):
            mine = sorted([r for r in rows if (r[1] < RES[0] / 2) == left_side], key=lambda r: r[2])
            ty_prev = -100
            for text, u, v in mine:
                ty = max(min(max(v - 16, 20), RES[1] - 60), ty_prev + 48)
                ty_prev = ty
                w = d.textlength(text, font=font)
                tx = 24 if left_side else RES[0] - 24 - w
                d.line([(u, v), (tx + w + 8 if left_side else tx - 8, ty + 16)], fill=(200, 30, 30), width=2)
                d.ellipse([u - 5, v - 5, u + 5, v + 5], fill=(200, 30, 30))
                d.rectangle([tx - 6, ty - 4, tx + w + 6, ty + 36], fill=(255, 255, 255))
                d.text((tx, ty), text, fill=(20, 20, 20), font=font)
        img.save(str(out / f"assembly_{name}_labelled.png"))
    for tag, cam in wrist.items():
        Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3]).save(str(out / f"assembly_wrist_{'right' if tag == 'R' else 'left'}.png"))
    gap = CL.arm_to_arm(tips["R_q"], tips["L_q"], X, Z, args.mount)
    print("GAP BETWEEN THE ARMS mm", round(gap[0] * 1000, 1), gap[1], "/", gap[2], flush=True)
    print("ASSEMBLY SHOTS", sorted(p.name for p in out.glob("assembly_*.png")), flush=True)
    app.close()


if __name__ == "__main__":
    main()
