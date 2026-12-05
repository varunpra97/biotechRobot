"""Cameras for the centrifuge envs, for the camera-only policy (cam_policy.py, cam_distill.py).

`with_cameras(Env)` returns the same env class with three RGB cameras per env; nothing else about the env changes
(same resets, action, success tests), so a policy can be compared with the controller on the same starts.

  top    fixed, looking down into the rotor            96 x 96
  side   fixed, oblique side view                      84 x 84
  wrist  on the hand, looking at the fingertips        112 x 112

What the camera policy is given besides the pictures (`proprio`): only what a real arm reports about itself --
finger positions, gripper command, the 7 joint angles and speeds, the last action, the hand's two axes and position
(forward kinematics) -- plus, for insert, which bore to use (the instruction). No tube pose, no bore pose.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch

RL = Path(__file__).resolve().parents[2] / "simulation" / "rl"
SPECS = {
    "top": dict(eye=(-0.10, -0.02, 0.42), look=(0.0, 0.0, 0.03), up=(0.0, 0.0, 1.0), focal=32.0, res=96),
    "side": dict(eye=(-0.30, -0.28, 0.24), look=(0.0, 0.0, 0.05), up=(0.0, 0.0, 1.0), focal=32.0, res=84),
    # hand frame: z out of the fingers (TCP at z = 0.1123), y the closing axis; the camera sits to the side on x
    "wrist": dict(eye=(0.075, 0.0, 0.035), look=(0.0, 0.0, 0.135), up=(-1.0, 0.0, 0.0), focal=24.0, res=112),
}
NAMES = ("top", "side", "wrist")
PROPRIO_DIM = 31 + 6 + 3


def look_at_xyzw(eye, look, up):
    """Rotation of an OpenGL-convention camera (looks along -z, y up) as an (x, y, z, w) quaternion."""
    f = np.asarray(look, float) - np.asarray(eye, float)
    f /= np.linalg.norm(f)
    r = np.cross(f, np.asarray(up, float))
    r /= np.linalg.norm(r)
    u = np.cross(r, f)
    R = np.stack([r, u, -f], axis=1)
    w = np.sqrt(max(0.0, 1.0 + R[0, 0] + R[1, 1] + R[2, 2])) / 2
    if w > 1e-6:
        q = np.array([(R[2, 1] - R[1, 2]) / (4 * w), (R[0, 2] - R[2, 0]) / (4 * w), (R[1, 0] - R[0, 1]) / (4 * w), w])
    else:                                              # 180 degree turn
        i = int(np.argmax(np.diag(R)))
        j, k = (i + 1) % 3, (i + 2) % 3
        s = np.sqrt(max(0.0, 1.0 + R[i, i] - R[j, j] - R[k, k])) * 2
        q = np.zeros(4)
        q[i], q[j], q[k], q[3] = s / 4, (R[j, i] + R[i, j]) / s, (R[k, i] + R[i, k]) / s, (R[k, j] - R[j, k]) / s
    return tuple(float(x) for x in q / np.linalg.norm(q))


def _make_cameras():
    import isaaclab.sim as sim_utils
    from isaaclab.sensors import Camera, CameraCfg
    from isaaclab.sim.utils.stage import get_current_stage
    from pxr import Usd

    c0 = np.load(RL / "assets" / "centrifuge_bores.npz")["point"][0]
    stage = get_current_stage()
    hand = next((str(p.GetPath()) for p in Usd.PrimRange(stage.GetPrimAtPath("/World/envs/env_0/Robot")) if p.GetName() == "hand"), None)
    if hand is None:
        raise RuntimeError("no prim named 'hand' under the robot: cannot mount the wrist camera")
    cams = {}
    for name in NAMES:
        s = SPECS[name]
        if name == "wrist":
            path, pos = hand.replace("/env_0/", "/env_.*/") + "/Cam_wrist", s["eye"]
        else:
            path, pos = f"/World/envs/env_.*/Cam_{name}", tuple(float(x) for x in c0 + np.array(s["eye"]))
            s = {**s, "eye": pos, "look": tuple(float(x) for x in c0 + np.array(s["look"]))}
        cams[name] = Camera(CameraCfg(
            prim_path=path, data_types=["rgb"], width=s["res"], height=s["res"],
            offset=CameraCfg.OffsetCfg(pos=pos, rot=look_at_xyzw(s["eye"], s["look"], s["up"]), convention="opengl"),
            spawn=sim_utils.PinholeCameraCfg(focal_length=s["focal"], focus_distance=400.0, horizontal_aperture=20.955,
                                             clipping_range=(0.02, 5.0))))
    return cams


def with_cameras(Env):
    class CamEnv(Env):
        def _setup_scene(self):
            scene = self.scene
            clone = scene.clone_environments

            def clone_with_cameras(*a, **k):              # the cameras have to exist before env_0 is copied
                self.cams = _make_cameras()
                for name, cam in self.cams.items():
                    scene.sensors["cam_" + name] = cam
                return clone(*a, **k)

            scene.clone_environments = clone_with_cameras
            try:
                super()._setup_scene()
            finally:
                scene.clone_environments = clone

        extra_renders = 0

        def images(self):
            """{name: (N, res, res, 3) uint8} of the state after the last step.
            The RTX renderer blends each frame with the previous ones (denoiser / temporal anti-aliasing), so right
            after a step the picture is a smear of the last few states (measured: re-rendering the SAME state still
            changed the wrist picture by 5 grey levels on average, halving with each pass). `extra_renders` more
            passes without stepping the physics let it settle on the current state."""
            for _ in range(self.extra_renders):
                self.sim.render()
                for cam in self.cams.values():
                    cam.update(0.0, force_recompute=True)
            out = {}
            for name in NAMES:
                x = self.cams[name].data.output["rgb"]
                x = x.torch if hasattr(x, "torch") else x
                out[name] = x[..., :3].to(torch.uint8)
            return out

    CamEnv.__name__ = Env.__name__ + "WithCameras"
    return CamEnv


def proprio(env, obs, task):
    """What the arm knows about itself, cut out of the env's observation (see the envs' docstrings), + the bore asked for."""
    p = torch.cat([obs[:, 12:37], obs[:, 43:49]], dim=-1) if task == "insert_joint" else obs[:, 15:46]
    bore = torch.zeros(obs.shape[0], 6, device=obs.device)
    if task == "insert_joint":
        bore.scatter_(1, env.bore.view(-1, 1).long(), 1.0)
    # where the hand is, from the joint angles (forward kinematics: a real arm knows this exactly), relative to a
    # fixed point of the bench near the rotor, in units of 10 cm. Without it the network had only raw joint angles
    # and scored 72 / 100 on remove: it came down a few millimetres off and knocked the tube.
    global _C0
    if _C0 is None:
        _C0 = torch.tensor(np.load(RL / "assets" / "centrifuge_bores.npz")["point"][0], dtype=torch.float32, device=obs.device)
    tcp, _ = env._tcp()
    hand = (tcp - env.scene.env_origins - _C0) * 10.0
    return torch.cat([p, bore, hand], dim=-1)


_C0 = None
