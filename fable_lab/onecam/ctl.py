"""Keeper's and recipes' side of a one-camera episode: start the simulator, send commands, read replies, camera maths.

Nothing here reads the simulator's ground truth: the server writes that to <episodes>/_private, which only score.py
opens. A recipe gets what a driver gets: the wrist's colour and depth pictures, the robot's own state, the camera's pose.

    python ctl.py start usb  <name> --seed N            start an episode and wait until it is ready
    python ctl.py start tube <name> --seed N [--task roundtrip]
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]                    # BiotechRobot
REPO = ROOT / "biotech-lab-robotics"
PY_ISAAC = ROOT / ".venv-isaac" / "Scripts" / "python.exe"
DATA = ROOT / "data" / "onecam"


def episodes(scene):
    return DATA / scene / "episodes"


def gpu_busy():
    """The project's GPU guard: (busy, reason)."""
    r = subprocess.run(["bash", str(REPO / "vision_pipeline/isaac_validation/gpu_guard.sh")], capture_output=True, text=True,
                       env={**os.environ, "GPU_GUARD_SELF_PID": str(os.getpid())})
    return r.returncode == 0, r.stdout.strip()


def start_server(scene, name, seed, task="roundtrip", wait_s=900, idle_s=3600):
    """Start the simulator for one episode; returns (process, episode dir) once task.json is there."""
    D = episodes(scene) / name
    if (D / "task.json").exists():
        raise RuntimeError(f"{D} already holds an episode")
    D.mkdir(parents=True, exist_ok=True)
    (D.parent / "_logs").mkdir(exist_ok=True)
    log = open(D.parent / "_logs" / f"{name}.log", "w")
    cmd = [str(PY_ISAAC), "fable_lab/onecam/server.py", "--scene", scene, "--out", str(D), "--seed", str(seed), "--idle_s", str(idle_s)]
    if scene == "tube":
        cmd += ["--task", task]
    # (started plainly: a simulator started detached, in its own process group, died as soon as the launching command returned)
    p = subprocess.Popen(cmd, cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"})
    t0 = time.time()
    while not (D / "task.json").exists():
        if p.poll() is not None:
            raise RuntimeError(f"server exited ({p.returncode}); see {log.name}")
        if time.time() - t0 > wait_s:
            p.kill()
            raise RuntimeError("server did not come up")
        time.sleep(1.0)
    return p, D


class Episode:
    """One running episode: send commands, read replies."""

    def __init__(self, D):
        self.D = Path(D)
        self.task = json.loads((self.D / "task.json").read_text())
        dims = self.task["known_dimensions_mm"]
        self.desk = dims.get("desk_top_height", dims.get("bench_top_height")) / 1000.0

    def next_k(self):
        k = 0
        while (self.D / f"cmd_{k:04d}.json").exists():
            k += 1
        return k

    def send(self, cmd, timeout=900):
        k = self.next_k()
        (self.D / f"cmd_{k:04d}.json").write_text(json.dumps(cmd))
        if cmd.get("op") == "quit":
            return k, None
        out = self.D / f"out_{k:04d}.json"
        t0 = time.time()
        while not out.exists():
            if time.time() - t0 > timeout:
                raise RuntimeError("no reply from the simulator")
            time.sleep(0.1)
        time.sleep(0.05)
        return k, json.loads(out.read_text())

    def moves(self, moves):
        return self.send({"op": "moves", "moves": list(moves)})

    def look(self):
        return self.send({"op": "look"})

    def reply(self, k):
        return json.loads((self.D / f"out_{int(k):04d}.json").read_text())

    def img_path(self, k, kind="W"):
        return self.D / f"obs_{int(k):04d}_{kind}.png"

    def cam(self, k):
        return Cam(self.reply(k)["state"]["cameras"]["W"])

    def depth(self, k):
        """The depth picture in metres along the camera's axis; 0 where there is no reading."""
        import cv2
        unit = self.reply(k)["state"]["cameras"]["W"]["depth"]["depth_unit_mm"]
        return cv2.imread(str(self.img_path(k, "D")), cv2.IMREAD_UNCHANGED).astype(np.float32) * unit / 1000.0


class Cam:
    """A pinhole camera as the replies give it: x right, y down, z forward. Pixel (u, v) is the picture's array index:
    the middle of pixel u is at u + 0.5 across, so the optical axis (at w / 2) falls between two pixels."""

    def __init__(self, c):
        self.p, self.R, self.f = np.array(c["pos"], float), np.array(c["R"], float), float(c["focal_px"])
        self.w, self.h = c["size"]

    def ray(self, u, v):
        """Direction of the viewing ray through pixel (u, v), scaled so that its camera-z part is 1."""
        return self.R @ np.array([(float(u) + 0.5 - self.w / 2) / self.f, (float(v) + 0.5 - self.h / 2) / self.f, 1.0])

    def at_depth(self, u, v, z):
        """The 3-D point at pixel (u, v) whose distance along the camera's axis is z."""
        return self.p + self.ray(u, v) * z

    def on_plane_z(self, u, v, z):
        d = self.ray(u, v)
        return self.p + d * ((z - self.p[2]) / d[2])

    def project(self, X):
        c = self.R.T @ (np.asarray(X, float) - self.p)
        return np.array([self.w / 2 - 0.5 + self.f * c[0] / c[2], self.h / 2 - 0.5 + self.f * c[1] / c[2]]), float(c[2])

    def cloud(self, depth, stride=1):
        """All readings of a depth picture as points in the robot frame: (N x 3 points, N x 2 pixels)."""
        v, u = np.nonzero(depth[::stride, ::stride] > 0)
        u, v = u * stride, v * stride
        z = depth[v, u]
        d = np.stack([(u + 0.5 - self.w / 2) / self.f, (v + 0.5 - self.h / 2) / self.f, np.ones(len(u))], axis=1) * z[:, None]
        return self.p + d @ self.R.T, np.stack([u, v], axis=1)


def rot_down(xdir):
    """Tool pointing straight down with its x axis along xdir (level): columns x, y, z."""
    x = np.array([xdir[0], xdir[1], 0.0], float)
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    return np.stack([x, np.cross(z, x), z], axis=1)


def rot_list(R):
    return [[round(float(v), 6) for v in row] for row in np.asarray(R)]


if __name__ == "__main__":
    if sys.argv[1] == "start":
        scene, name = sys.argv[2], sys.argv[3]
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        task = sys.argv[sys.argv.index("--task") + 1] if "--task" in sys.argv else "roundtrip"
        busy, why = gpu_busy()
        if busy and "--force" not in sys.argv:
            sys.exit("GPU busy: " + why)
        p, D = start_server(scene, name, seed, task)
        print("ready:", D, "pid", p.pid)
