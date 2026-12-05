"""A first look at whether the two-arm scene holds together: builds one task's scene, lets it settle, prints what the
private record says, and writes the two WRIST cameras' pictures (there is no other camera in the scene).

    ../.venv-isaac/Scripts/python.exe fable_lab/twoarm/preview.py --out ../data/twoarm/previews --task attach_pipette
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("--task", default="attach_pipette")
ap.add_argument("--seed", type=int, default=1)
ap.add_argument("--no_arms", action="store_true")
pargs, _ = ap.parse_known_args()

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene5 as S5  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402

S2, L5, K, L3, app, args = S5.S2, S5.L5, S5.K, S5.L3, S5.app, S5.args


def main():
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from PIL import Image

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    M, robots = S5.build(pargs.task, np.random.default_rng(pargs.seed), arms=not pargs.no_arms)
    views = {}
    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    arts = {}
    for name, (root, links, wrist, C) in robots.items():
        art = Articulation(root)
        names = list(art.dof_names)
        base = L5.arm_base(name)
        T = np.eye(4)                                        # as the server starts them: tilted 30 degrees outward, 0.22 m out, 0.16 m up
        o, t = base[:3, 0], np.radians(30.0)
        T[:3, 2] = o * np.sin(t) - np.array([0, 0, 1.0]) * np.cos(t)
        T[:3, 0] = -o * np.cos(t) - np.array([0, 0, 1.0]) * np.sin(t)
        T[:3, 1] = np.cross(T[:3, 2], T[:3, 0])
        T[:3, 3] = base[:3, 3] + o * 0.22 + np.array([0, 0, 0.16])
        sols = K.ik(T, L3.TOOL, base, n_seeds=96)
        q = np.zeros(len(names))
        if len(sols):
            s = max(sols, key=lambda s: float(np.minimum(s - K.LO, K.HI - s).min()))
            for k in range(6):
                q[names.index(f"joint{k + 1}")] = s[k]
        for n in S5.S3.FINGER_JOINTS:
            q[names.index(n)] = 0.02
        art.set_joint_positions(q.reshape(1, -1))
        art.set_joint_position_targets(q.reshape(1, -1))
        arts[name] = (art, q)
        views["wrist_" + name] = wrist
        print("arm", name, "start pose solutions:", len(sols), flush=True)
    for i in range(240):
        for art, q in arts.values():
            art.set_joint_position_targets(q.reshape(1, -1))
        app.update()
        M.update(1 / 60.0)
        if i in (0, 60, 239):
            print("t", round(M.t, 2), json.dumps(M.truth())[:1500], flush=True)
    print("events:", json.dumps(M.events), flush=True)
    for name, cam in views.items():
        fr = cam.get_current_frame()
        Image.fromarray(np.asarray(fr["rgb"])[..., :3]).save(str(out / f"{pargs.task}_{name}.png"))
        if "distance_to_image_plane" in fr:
            d = np.asarray(fr["distance_to_image_plane"])
            print(name, "depth: min", float(np.nanmin(d)), "median", float(np.nanmedian(d)), flush=True)
            np.save(out / f"{pargs.task}_{name}_depth.npy", d.astype(np.float32))
    print("PREVIEW DONE", flush=True)
    app.close()


if __name__ == "__main__":
    main()
