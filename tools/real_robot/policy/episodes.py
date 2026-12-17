"""Episode folders: what the wrist camera saw and what the arm did, step by step, whoever was driving.

One folder per episode:

    meta.json        task text, rate, joint names, camera size, depth scale, who drove, success (true/false/null)
    steps.npz        t [N] s, q [N, 7] deg (measured), cmd [N, 7] deg (commanded, NaN where none), driver [N] index
    rgb/000000.jpg   colour picture of step 0, ...
    depth/000000.png 16-bit depth of step 0 (only if the camera gave depth)

The recorder does not care who drives (Fable, the leader arm, the local model): every step carries a driver
name, so later training can pick. Pictures are written by a helper thread, so add() returns in well under a
millisecond and can sit inside the control loop.

Needs only numpy and OpenCV.
"""
from __future__ import annotations

import json
import queue
import re
import threading
import time
from pathlib import Path

import cv2
import numpy as np

from policyio import JOINTS

FORMAT = 1
NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,80}$")
FILE_OK = re.compile(r"^(meta\.json|steps\.npz|rgb/\d{6}\.jpg|depth/\d{6}\.png)$")


class EpisodeWriter:
    def __init__(self, root, task, rate_hz, name=None, camera=None, depth_scale=1e-4, notes=""):
        name = name or time.strftime("ep_%Y%m%d_%H%M%S")
        if not NAME_OK.match(name):
            raise ValueError(f"episode name {name!r}: letters, digits, _ . - only")
        self.dir = Path(root) / name
        (self.dir / "rgb").mkdir(parents=True, exist_ok=False)
        self.meta = {"format": FORMAT, "task": task, "rate_hz": float(rate_hz), "joints": JOINTS, "units": "deg",
                     "camera": camera or {}, "depth_scale": depth_scale, "notes": notes, "drivers": [],
                     "started": time.strftime("%Y-%m-%dT%H:%M:%S"), "success": None, "comment": ""}
        self.t, self.q, self.cmd, self.drv = [], [], [], []
        self.has_depth = False
        self._q = queue.Queue(maxsize=256)
        self._err = None
        self._th = threading.Thread(target=self._work, daemon=True)
        self._th.start()

    def _work(self):
        while True:
            item = self._q.get()
            if item is None:
                return
            path, img, params = item
            try:
                if not cv2.imwrite(str(path), img, params):
                    self._err = f"could not write {path}"
            except Exception as e:                     # keep the control loop alive; close() reports it
                self._err = f"{path}: {e}"

    def add(self, t, q_deg, cmd_deg, rgb_bgr, depth_u16=None, driver="unknown"):
        """One step. q_deg: 7 measured angles. cmd_deg: 7 commanded angles or None. Pictures are copied."""
        i = len(self.t)
        if driver not in self.meta["drivers"]:
            self.meta["drivers"].append(driver)
        self.t.append(float(t))
        self.q.append(np.asarray(q_deg, np.float32).reshape(7))
        self.cmd.append(np.full(7, np.nan, np.float32) if cmd_deg is None else np.asarray(cmd_deg, np.float32).reshape(7))
        self.drv.append(self.meta["drivers"].index(driver))
        if i == 0:
            self.meta["camera"].setdefault("width", int(rgb_bgr.shape[1]))
            self.meta["camera"].setdefault("height", int(rgb_bgr.shape[0]))
        self._q.put((self.dir / "rgb" / f"{i:06d}.jpg", rgb_bgr.copy(), [cv2.IMWRITE_JPEG_QUALITY, 92]))
        if depth_u16 is not None:
            if not self.has_depth:
                (self.dir / "depth").mkdir(exist_ok=True)
                self.has_depth = True
            self._q.put((self.dir / "depth" / f"{i:06d}.png", depth_u16.copy(), [cv2.IMWRITE_PNG_COMPRESSION, 1]))
        return i

    def close(self, success=None, comment=""):
        """success: True, False, or None when nobody judged it. Returns the folder."""
        self._q.put(None)
        self._th.join()
        self.meta.update(success=success, comment=comment, steps=len(self.t), has_depth=self.has_depth)
        n = len(self.t)
        np.savez(self.dir / "steps.npz", t=np.asarray(self.t, np.float64),
                 q=np.stack(self.q) if n else np.zeros((0, 7), np.float32),
                 cmd=np.stack(self.cmd) if n else np.zeros((0, 7), np.float32),
                 driver=np.asarray(self.drv, np.int8))
        (self.dir / "meta.json").write_text(json.dumps(self.meta, indent=1))
        if self._err:
            raise RuntimeError(f"episode {self.dir.name}: a picture was not saved ({self._err})")
        return self.dir


def set_result(ep_dir, success, comment=""):
    """Record afterwards whether the episode did the task (a person's or Fable's judgement)."""
    p = Path(ep_dir) / "meta.json"
    meta = json.loads(p.read_text())
    meta.update(success=success, comment=comment)
    p.write_text(json.dumps(meta, indent=1))


def list_episodes(root):
    return sorted(p.parent for p in Path(root).glob("*/meta.json") if (p.parent / "steps.npz").exists())


def load(ep_dir):
    ep_dir = Path(ep_dir)
    meta = json.loads((ep_dir / "meta.json").read_text())
    z = np.load(ep_dir / "steps.npz")
    return {"dir": ep_dir, "meta": meta, "t": z["t"], "q": z["q"], "cmd": z["cmd"], "driver": z["driver"]}


def read_rgb(ep_dir, i):
    img = cv2.imread(str(Path(ep_dir) / "rgb" / f"{i:06d}.jpg"), cv2.IMREAD_COLOR)
    if img is None:
        raise FileNotFoundError(f"{ep_dir}: colour picture {i} is missing")
    return img


def read_depth(ep_dir, i):
    p = Path(ep_dir) / "depth" / f"{i:06d}.png"
    return cv2.imread(str(p), cv2.IMREAD_UNCHANGED) if p.exists() else None
