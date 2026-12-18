"""Who drives: the switch, the recorder, and the rule for calling Fable (robot computer, MacBook).

ModeStore    the choice "fable" or "local", kept in a small file so the web page's button and the
             control loop see the same thing, and a restart keeps it.
Shared       the control loop's latest picture, angles and command, for the recorder and the model client.
Recorder     writes an episode at a steady rate from Shared, whoever is driving. Run it around Fable's
             own episodes too: those are the lessons the local model learns from.
Watch        decides each tick whether the local model may go on or Fable must be asked, and why.
run_local    one task with the local model first and Fable behind it. The robot, camera and Fable are
             handed in as functions, so this file knows nothing about motors or about how Fable is called.

Needs only numpy and OpenCV.
"""
from __future__ import annotations

import json
import threading
import time
from pathlib import Path

import numpy as np

from client import ChunkRunner, limit
from episodes import EpisodeWriter

MODES = ("fable", "local")


class ModeStore:
    def __init__(self, path, default="fable"):
        self.path, self._lock = Path(path), threading.Lock()
        self.mode = default
        try:
            m = json.loads(self.path.read_text())["mode"]
            if m in MODES:
                self.mode = m
        except (OSError, ValueError, KeyError):
            pass

    def get(self):
        with self._lock:
            return self.mode

    def set(self, mode):
        if mode not in MODES:
            raise ValueError(f"mode must be one of {MODES}")
        with self._lock:
            self.mode = mode
            self.path.parent.mkdir(parents=True, exist_ok=True)
            self.path.write_text(json.dumps({"mode": mode, "set": time.strftime("%Y-%m-%dT%H:%M:%S")}))
        return mode


class Shared:
    """Latest state, written by the control loop (and the camera thread), read by the recorder and the model client."""

    def __init__(self, depth_scale=1e-4):
        self._lock = threading.Lock()
        self.rgb = self.depth = self.q = self.cmd = None
        self.t_rgb = 0.0
        self.driver, self.depth_scale = "unknown", depth_scale

    def put_picture(self, rgb_bgr, depth_u16=None, t=None):
        with self._lock:
            self.rgb, self.depth, self.t_rgb = rgb_bgr, depth_u16, time.monotonic() if t is None else t

    def put_robot(self, q_deg, cmd_deg=None, driver=None):
        with self._lock:
            self.q = np.asarray(q_deg, np.float32).copy()
            self.cmd = None if cmd_deg is None else np.asarray(cmd_deg, np.float32).copy()
            if driver:
                self.driver = driver

    def snapshot(self):
        with self._lock:
            return self.t_rgb, self.rgb, self.depth, self.q, self.cmd, self.driver

    def obs(self):
        """For ChunkRunner: (capture time, colour, depth, angles, depth scale)."""
        t, rgb, depth, q, _, _ = self.snapshot()
        if rgb is None or q is None:
            raise_not_ready()
        return t, rgb, depth, q, self.depth_scale


def raise_not_ready():
    from client import PolicyError
    raise PolicyError("no picture or no joint angles yet")


class Recorder:
    """skip_still: while neither the measured angles nor the command change by still_deg, only the first
    keep_still_s of the standstill is written (Fable thinks for seconds to minutes; those steps are dropped in
    training anyway and would fill the disk). Step times stay true, so the gaps can be seen in steps.npz."""

    def __init__(self, shared, root, task, rate_hz=30.0, name=None, notes="", skip_still=True, still_deg=0.2, keep_still_s=0.7):
        self.shared, self.rate = shared, rate_hz
        self.skip_still, self.still_deg, self.keep_still_s = skip_still, still_deg, keep_still_s
        self.skipped = 0
        self.writer = EpisodeWriter(root, task, rate_hz, name=name, depth_scale=shared.depth_scale, notes=notes)
        self._stop, self._th = threading.Event(), threading.Thread(target=self._loop, daemon=True)
        self.late = 0

    def start(self):
        self._th.start()
        return self

    def _loop(self):
        t0, n = time.monotonic(), 0
        ref, t_change = None, t0
        while not self._stop.is_set():
            _, rgb, depth, q, cmd, driver = self.shared.snapshot()
            if rgb is not None and q is not None:
                now = time.monotonic()
                pose = np.concatenate([q, q if cmd is None else cmd])
                if ref is None or np.abs(pose - ref).max() > self.still_deg:
                    ref, t_change = pose, now
                if not self.skip_still or now - t_change <= self.keep_still_s:
                    self.writer.add(now - t0, q, cmd, rgb, depth, driver)
                else:
                    self.skipped += 1
            n += 1
            wait = t0 + n / self.rate - time.monotonic()
            if wait < -1.0 / self.rate:                       # fell behind: skip ahead instead of bunching steps
                self.late += 1
                n = int((time.monotonic() - t0) * self.rate) + 1
                wait = t0 + n / self.rate - time.monotonic()
            self._stop.wait(max(0.0, wait))

    def stop(self, success=None, comment=""):
        self._stop.set()
        self._th.join()
        return self.writer.close(success, comment)


class Watch:
    """Reasons to stop the local model and ask Fable. tick() returns None or (reason, text):

    link       no fresh answer from the GPU computer for link_s           -> Fable takes over
    untrusted  the model has flagged its own answers for untrusted_s      -> Fable takes over
    still      the arm has not moved still_deg for still_s                -> Fable says: done, go on, or takes over
    check      every check_s seconds, if asked for (0 = off)              -> the same question
    time       the task has run for max_s                                 -> the same question
    """

    def __init__(self, link_s=1.5, untrusted_s=1.0, still_s=4.0, still_deg=1.0, check_s=0.0, max_s=180.0):
        self.link_s, self.untrusted_s, self.still_s, self.still_deg = link_s, untrusted_s, still_s, still_deg
        self.check_s, self.max_s = check_s, max_s
        self.reset(time.monotonic(), None)

    def reset(self, now, q):
        self.t0 = self.t_check = self.t_moved = now
        self.t_bad = None
        self.q_ref = None if q is None else np.asarray(q, np.float32).copy()

    def tick(self, now, info, q):
        q = np.asarray(q, np.float32)
        age = info["link_age_s"]
        if (age is None and now - self.t0 > self.link_s) or (age is not None and age > self.link_s):
            return "link", f"no answer from the GPU computer for {self.link_s} s ({info['error'] or 'no reply yet'})"
        if info["trusted"] is False:
            self.t_bad = now if self.t_bad is None else self.t_bad
            if now - self.t_bad >= self.untrusted_s:
                return "untrusted", info["why"]
        else:
            self.t_bad = None
        if self.q_ref is None or np.abs(q - self.q_ref).max() > self.still_deg:
            self.q_ref, self.t_moved = q.copy(), now
        if now - self.t_moved >= self.still_s:
            return "still", f"the arm has not moved {self.still_deg} deg for {self.still_s} s"
        if now - self.t0 >= self.max_s:
            return "time", f"the task has run for {self.max_s} s"
        if self.check_s > 0 and now - self.t_check >= self.check_s:
            self.t_check = now
            return "check", f"regular look every {self.check_s} s"
        return None


def run_local(*, task, client, shared, read_q, send_cmd, judge, takeover, limits_deg, log=print,
              rate_hz=100.0, max_speed_deg_s=60.0, gripper_speed_deg_s=180.0, watch=None, stop=None,
              ask_every_s=0.1):
    """One task, local model first, Fable behind it. Returns {"result", "fable_calls": [...], "seconds"}.

    read_q()             -> 7 measured angles, deg (called every tick, on this thread)
    send_cmd(cmd)        -> send 7 angles to the motors
    judge(reason, text)  -> "done" | "continue" | "takeover": Fable looks at the scene (the caller's own Fable call)
    takeover(reason, text) -> True/False: Fable finishes the task with the caller's existing Fable loop.
                            It must keep calling shared.put_robot(..., driver="fable") so its moves are recorded.
    limits_deg           -> (low[7], high[7])
    stop                 -> threading.Event; set it (web page, Ctrl+C) to end at once with result "stopped"

    Motors must already be on and holding. Nothing here switches a motor on or off.
    """
    watch = watch or Watch()
    low, high = (np.asarray(v, np.float32) for v in limits_deg)
    calls, t_start, dt = [], time.monotonic(), 1.0 / rate_hz
    max_step = np.full(7, max_speed_deg_s * dt, np.float32)
    max_step[6] = gripper_speed_deg_s * dt                     # the gripper is taught as a jump of its command
    runner = ChunkRunner(client, shared.obs, task, period_s=ask_every_s)
    q = np.asarray(read_q(), np.float32)
    cmd = q.copy()
    shared.put_robot(q, cmd, "local")
    runner.start()
    watch.reset(time.monotonic(), q)
    result = None
    try:
        nxt = time.monotonic()
        while result is None:
            if stop is not None and stop.is_set():
                result = "stopped"
                break
            now = time.monotonic()
            q = np.asarray(read_q(), np.float32)
            target, info = runner.target(now)
            if target is not None and info["trusted"] is not False:
                cmd = limit(target, cmd, max_step, low, high)
            send_cmd(cmd)                                      # with no usable answer the arm holds its last command
            shared.put_robot(q, cmd, "local")
            why = watch.tick(now, info, q)
            if why:
                reason, text = why
                verdict = "takeover" if reason in ("link", "untrusted") else judge(reason, text)
                calls.append({"t": round(now - t_start, 2), "reason": reason, "text": text, "verdict": verdict})
                log(f"local model stopped for Fable: {reason}: {text} -> {verdict}")
                if verdict == "done":
                    result = "done by the local model"
                elif verdict == "takeover":
                    runner.stop()
                    ok = takeover(reason, text)
                    result = "done after a Fable takeover" if ok else "not done (Fable takeover failed)"
                else:
                    watch.reset(time.monotonic(), q)
            nxt += dt
            time.sleep(max(0.0, nxt - time.monotonic()))
    finally:
        runner.stop()
    return {"result": result, "fable_calls": calls, "seconds": round(time.monotonic() - t_start, 1)}
