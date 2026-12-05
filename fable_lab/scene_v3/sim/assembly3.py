"""Pictures of scene 3 as it stands: the reBot arm on the bench with the gripper pointing straight down over the
work stand, seen by the third-person camera, by the wrist camera, and from above.

    ../.venv-isaac/Scripts/python.exe fable_lab/scene_v3/sim/assembly3.py --out fable_lab/scene_v3/previews
"""
from __future__ import annotations

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene3 as S3  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402

S2, L, L3, K, app, args = S3.S2, S3.L, S3.L3, S3.K, S3.app, S3.args


def main():
    import omni.replicator.core as rep
    import omni.timeline
    from isaacsim.core.prims import Articulation
    from isaacsim.sensors.camera import Camera
    from PIL import Image

    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    free, root, links, wrist, C, third = S3.build("load")
    rep.create.camera(position=(0.0, 0.34, 3.0), look_at=(0.0, 0.341, 0.9), name="top", focal_length=24.0)
    top = Camera("/Replicator/top_Xform/top", resolution=(1280, 960))
    top.initialize()
    omni.timeline.get_timeline_interface().play()
    for _ in range(5):
        app.update()
    art = Articulation(root)
    names = list(art.dof_names)
    print("joints:", names, flush=True)
    base = L3.arm_base(L.BENCH_TOP)
    # gripper straight down, 5 cm above the tube in the stand's first nest, closing along the bench (x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = (0.0, -1.0, 0.0), (-1.0, 0.0, 0.0), (0.0, 0.0, -1.0)
    T[:3, 3] = L.stand_nest(0) + np.array([0.0, 0.0, 0.05])
    sols = K.ik(T, L3.TOOL, base, n_seeds=96)
    print("solutions for the pose above the stand:", len(sols), flush=True)
    q = np.zeros(len(names))
    if len(sols):
        s = min(sols, key=lambda s: float(np.abs(s).sum()))
        for k in range(6):
            q[names.index(f"joint{k + 1}")] = s[k]
    for n in S3.FINGER_JOINTS:
        q[names.index(n)] = 0.02
    art.set_joint_positions(q.reshape(1, -1))
    art.set_joint_position_targets(q.reshape(1, -1))
    for _ in range(90):
        app.update()
    jp = np.asarray(art.get_joint_positions()).reshape(-1)
    print("joint error after settling (rad):", np.round(jp - q, 4).tolist(), flush=True)
    Tm = K.fk(np.array([[jp[names.index(f"joint{k + 1}")] for k in range(6)]]), L3.TOOL, base)[0][0]
    print("tool point by the model:", np.round(Tm[:3, 3], 4).tolist(), "wanted", np.round(T[:3, 3], 4).tolist(), flush=True)
    w = S2.ls.get_prim_world_pose(links["gripper_end"])
    G = K.fk(np.array([[jp[names.index(f"joint{k + 1}")] for k in range(6)]]), K.GRIPPER, base)[0][0]
    print("gripper body in the simulator:", np.round(np.asarray(w[:3], float), 4).tolist(), "by the model:", np.round(G[:3, 3], 4).tolist(), flush=True)
    for name, cam in (("third_person", third), ("wrist", wrist), ("top", top)):
        Image.fromarray(np.asarray(cam.get_current_frame()["rgb"])[..., :3]).save(str(out / f"{name}.png"))
        print("wrote", out / f"{name}.png", flush=True)
    app.close()


if __name__ == "__main__":
    main()
