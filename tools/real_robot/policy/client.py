"""The robot computer's side of the local driver (MacBook). Needs only numpy and OpenCV.

PolicyClient   talks to server.py on the GPU computer: ask for the next chunk, upload an episode.
ChunkRunner    keeps asking in a helper thread while the control loop runs, and tells the loop at any
               moment which joint angles to command now.

Timing: the server's answer row j is where the arm was, in the episodes it learned from, (j + 1 + lead)
steps after such a picture (lead is set in training, to make up for the motors' lag). The runner stamps each
picture with the clock at capture and target(now) reads row (now - capture) * rate - 1, so the answer's
delay on the network does not shift the motion.
"""
from __future__ import annotations

import http.client
import json
import tarfile
import tempfile
import threading
import time
from pathlib import Path
from urllib.parse import urlparse

import numpy as np

import policyio as pio


class PolicyError(RuntimeError):
    pass


class PolicyClient:
    def __init__(self, url, token="", timeout_s=2.0):
        u = urlparse(url if "//" in url else "http://" + url)
        self.host, self.port, self.token, self.timeout = u.hostname, u.port or 8770, token, timeout_s
        self._conn, self._lock = None, threading.Lock()

    def _call(self, method, path, body=None, ctype="application/json"):
        headers = {"X-Token": self.token}
        if body is not None:
            headers["Content-Type"] = ctype
        with self._lock:
            for attempt in (0, 1):
                try:
                    if self._conn is None:
                        self._conn = http.client.HTTPConnection(self.host, self.port, timeout=self.timeout)
                    self._conn.request(method, path, body=body, headers=headers)
                    resp = self._conn.getresponse()
                    data = resp.read()
                    break
                except (OSError, http.client.HTTPException) as e:
                    if self._conn is not None:
                        self._conn.close()
                    self._conn = None
                    if attempt:
                        raise PolicyError(f"GPU computer {self.host}:{self.port} not reachable: {e}") from None
        out = json.loads(data)
        if resp.status != 200:
            raise PolicyError(f"GPU computer answered {resp.status}: {out.get('error')}")
        return out

    def health(self):
        return self._call("GET", "/health")

    def act(self, rgb_bgr, depth_u16, q_deg, task, depth_scale=1e-4):
        body = json.dumps({"rgb": pio.jpg_b64(rgb_bgr), "depth": None if depth_u16 is None else pio.png_b64(depth_u16),
                           "depth_scale": depth_scale, "q": [float(v) for v in q_deg], "task": task})
        r = self._call("POST", "/act", body.encode())
        r["actions"] = np.asarray(r["actions"], np.float32)
        return r

    def upload_episode(self, ep_dir, timeout_s=900.0):
        """Send one recorded episode folder to the GPU computer as a single archive (the pictures are already
        compressed, so it is a plain tar, written beside the episode and removed afterwards).
        Returns {"files": n, "bytes": n} as the GPU computer counted them."""
        ep_dir = Path(ep_dir)
        files = [ep_dir / "meta.json", ep_dir / "steps.npz"] + sorted(ep_dir.glob("rgb/*.jpg")) + sorted(ep_dir.glob("depth/*.png"))
        with tempfile.NamedTemporaryFile(dir=ep_dir.parent, prefix=ep_dir.name + "_", suffix=".tar", delete=False) as tmp:
            tar_path = Path(tmp.name)
        try:
            with tarfile.open(tar_path, "w") as tar:
                for f in files:
                    tar.add(f, arcname=f.relative_to(ep_dir).as_posix())
            conn = http.client.HTTPConnection(self.host, self.port, timeout=timeout_s)
            try:
                with open(tar_path, "rb") as body:
                    conn.request("PUT", f"/episode_tar/{ep_dir.name}", body=body,
                                 headers={"X-Token": self.token, "Content-Type": "application/x-tar",
                                          "Content-Length": str(tar_path.stat().st_size)})
                    resp = conn.getresponse()
                    out = json.loads(resp.read())
            except (OSError, http.client.HTTPException) as e:
                raise PolicyError(f"upload to {self.host}:{self.port} failed: {e}") from None
            finally:
                conn.close()
            if resp.status != 200:
                raise PolicyError(f"GPU computer answered {resp.status}: {out.get('error')}")
            return out
        finally:
            tar_path.unlink(missing_ok=True)


class ChunkRunner:
    """get_obs() must return (t_capture from time.monotonic(), rgb_bgr, depth_u16 or None, q_deg[7], depth_scale)
    and must be safe to call from another thread (hand out the control loop's latest copies; do not touch the
    motor bus in it)."""

    def __init__(self, client, get_obs, task, pause_s=0.05, keep=3, blend=0.5):
        self.client, self.get_obs, self.task = client, get_obs, task
        self.pause_s, self.keep, self.blend = pause_s, keep, blend
        self.chunks = []                      # newest last: (t_capture, actions, rate, reply)
        self.last_ok = None                   # clock of the newest good answer
        self.error = ""
        self._lock, self._stop, self._th = threading.Lock(), threading.Event(), None

    def start(self):
        self._stop.clear()
        with self._lock:
            self.chunks, self.last_ok, self.error = [], None, ""
        self._th = threading.Thread(target=self._loop, daemon=True)
        self._th.start()

    def stop(self):
        self._stop.set()
        if self._th:
            self._th.join(timeout=5)

    def _loop(self):
        while not self._stop.is_set():
            try:
                t, rgb, depth, q, scale = self.get_obs()
                r = self.client.act(rgb, depth, q, self.task, scale)
                with self._lock:
                    self.chunks = (self.chunks + [(t, r["actions"], float(r["rate_hz"]), r)])[-self.keep:]
                    self.last_ok, self.error = time.monotonic(), ""
            except PolicyError as e:
                with self._lock:
                    self.error = str(e)
                self._stop.wait(0.2)
            self._stop.wait(self.pause_s)

    def target(self, now=None):
        """-> (7 angles to command now, or None when no answer covers this moment; info for the Fable decision)."""
        now = time.monotonic() if now is None else now
        with self._lock:
            chunks, last_ok, error = list(self.chunks), self.last_ok, self.error
        info = {"link_age_s": None if last_ok is None else now - last_ok, "error": error, "trusted": None, "why": "",
                "spread_deg": None, "unfamiliar": None}
        if chunks:
            r = chunks[-1][3]
            info.update(trusted=bool(r["trusted"]), why=r["why"], spread_deg=r["spread_deg"], unfamiliar=r["unfamiliar"])
        total, weight, w = np.zeros(7, np.float64), 0.0, 1.0
        for t, act, rate, _ in reversed(chunks):                  # newest first, older answers count less
            k = (now - t) * rate - 1.0
            if -1.0 <= k <= len(act) - 1:
                k = max(0.0, k)
                i = min(int(k), len(act) - 2) if len(act) > 1 else 0
                f = k - i if len(act) > 1 else 0.0
                row = act[i] * (1 - f) + act[min(i + 1, len(act) - 1)] * f
                total += w * row
                weight += w
            w *= self.blend
        return (None if weight == 0 else (total / weight).astype(np.float32)), info


def limit(target, prev_cmd, max_step_deg, low, high):
    """Never ask for more than max_step_deg per tick, never outside the joint limits."""
    step = np.clip(np.asarray(target, np.float32) - prev_cmd, -max_step_deg, max_step_deg)
    return np.clip(prev_cmd + step, low, high)
