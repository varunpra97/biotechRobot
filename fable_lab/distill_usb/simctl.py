"""Talk to scene 4's command server (loop4_server.py) from Python, and the picture geometry the recipe needs.

Nothing here reads the simulator's ground truth: the server writes that to <episodes>/_private, which only
score.py opens. What the recipe gets is what a driver gets: pictures, the robot's own state, camera poses.
"""
from __future__ import annotations

import json
import os
import subprocess
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[3]                    # BiotechRobot
REPO = ROOT / "biotech-lab-robotics"
PY_ISAAC = ROOT / ".venv-isaac" / "Scripts" / "python.exe"
EPISODES = ROOT / "data" / "distill_usb" / "episodes"


def gpu_busy():
    """The project's GPU guard: (busy, reason)."""
    r = subprocess.run(["bash", str(REPO / "vision_pipeline/isaac_validation/gpu_guard.sh")], capture_output=True, text=True,
                       env={**os.environ, "GPU_GUARD_SELF_PID": str(os.getpid())})
    return r.returncode == 0, r.stdout.strip()


def start_server(name, seed, wait_s=600, wide=False):
    """Start the simulator for one episode; returns (process, episode dir) once task.json is there."""
    D = EPISODES / name
    if (D / "task.json").exists():
        raise RuntimeError(f"{D} already holds an episode")
    D.mkdir(parents=True, exist_ok=True)
    log = open(D / "server.log", "w")
    p = subprocess.Popen([str(PY_ISAAC), "fable_lab/distill_usb/server_wide.py" if wide else "fable_lab/scene_v4/sim/loop4_server.py", "--out", str(D), "--seed", str(seed), "--idle_s", "1800"],
                         cwd=str(REPO), stdout=log, stderr=subprocess.STDOUT, env={**os.environ, "OMNI_KIT_ACCEPT_EULA": "YES"})
    t0 = time.time()
    while not (D / "task.json").exists():
        if p.poll() is not None:
            raise RuntimeError(f"server exited ({p.returncode}); see {D / 'server.log'}")
        if time.time() - t0 > wait_s:
            p.kill()
            raise RuntimeError("server did not come up")
        time.sleep(1.0)
    return p, D


class Episode:
    """One running episode: send commands, read replies. Counts commands."""

    def __init__(self, D):
        self.D = Path(D)
        self.task = json.loads((self.D / "task.json").read_text())
        self.desk = self.task["known_dimensions_mm"]["desk_top_height"] / 1000.0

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

    def moves(self, moves, cams=("W", "T")):
        return self.send({"op": "moves", "cams": list(cams), "moves": list(moves)})

    def look(self, cams=("W", "T")):
        return self.send({"op": "look", "cams": list(cams)})

    def reply(self, k):
        return json.loads((self.D / f"out_{int(k):04d}.json").read_text())

    def img_path(self, k, cam):
        return self.D / f"obs_{int(k):04d}_{cam}.png"

    def cam(self, k, cam="W"):
        return Cam(self.reply(k)["state"]["cameras"][cam])


class Cam:
    """A pinhole camera as the replies give it: x right, y down, z forward. Pixel (u, v) here means the picture's array index:
    the middle of pixel u is u + 0.5 across, so the optical axis (at w / 2) falls between two pixels."""

    def __init__(self, c):
        self.p, self.R, self.f = np.array(c["pos"], float), np.array(c["R"], float), float(c["focal_px"])
        self.w, self.h = c["size"]

    def ray(self, u, v):
        d = self.R @ np.array([(float(u) + 0.5 - self.w / 2) / self.f, (float(v) + 0.5 - self.h / 2) / self.f, 1.0])
        return d / np.linalg.norm(d)

    def on_plane_z(self, u, v, z):
        """Where the viewing ray of pixel (u, v) meets the horizontal plane at height z."""
        d = self.ray(u, v)
        return self.p + d * ((z - self.p[2]) / d[2])

    def on_plane(self, u, v, point, normal):
        d = self.ray(u, v)
        n = np.asarray(normal, float)
        return self.p + d * (((np.asarray(point, float) - self.p) @ n) / (d @ n))

    def project(self, X):
        c = self.R.T @ (np.asarray(X, float) - self.p)
        return np.array([self.w / 2 - 0.5 + self.f * c[0] / c[2], self.h / 2 - 0.5 + self.f * c[1] / c[2]]), float(c[2])


def tri(cam1, uv1, cam2, uv2):
    """Closest point between two viewing rays, and how far they miss each other (m)."""
    d1, d2 = cam1.ray(*uv1), cam2.ray(*uv2)
    t, *_ = np.linalg.lstsq(np.stack([d1, -d2], axis=1), cam2.p - cam1.p, rcond=None)
    a, b = cam1.p + t[0] * d1, cam2.p + t[1] * d2
    return (a + b) / 2, float(np.linalg.norm(a - b))


def rot_down(xdir):
    """Tool orientation (axes as columns) for a gripper pointing straight down with tool x along the horizontal xdir."""
    x = np.array([xdir[0], xdir[1], 0.0], float)
    x /= np.linalg.norm(x)
    z = np.array([0.0, 0.0, -1.0])
    y = np.cross(z, x)
    return np.stack([x, y, z], axis=1)


def rot_list(R):
    return [[round(float(v), 5) for v in row] for row in np.asarray(R)]
