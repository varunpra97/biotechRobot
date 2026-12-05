"""What every two-arm recipe shares (the two-arm counterpart of onecam/recipe_base.py): the episode's state file, asking
the small model where things are in one wrist camera's picture, handing a question or the whole episode to the
teacher (Fable) when a check fails, and resuming after the teacher has answered.

A recipe is a task's skills.md (data/twoarm/<task>/skills.md, what the Fable-only drivers arrived at) written once
as a program with blanks.
  small model   fills the blanks: "where is X in this picture" (onecam/vlm_server.py, task "twoarm")
  the recipe    turns those points into measurements with the depth picture and the stated sizes, sends the moves the
                skills file prescribes to BOTH arms, and checks each step with numbers the robot has itself
  Fable         is asked when a check fails: to answer the small model's question for one picture ("point"), or to
                finish the episode ("takeover")

A recipe never reads the true positions, and there is no camera but the two on the wrists. It stops with exit code 3
after writing need_teacher.json; put the teacher's answer into teacher_answers.json
({"points": {"<k><cam>": {name: [u, v] or null}}}) or let the teacher finish the episode, and run the same command again.
The simulator is started separately (server.py) and must outlive a stop.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_<task>.py <episode dir>
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent / "onecam"))
import geom  # noqa: E402,F401
import vlmc  # noqa: E402
from ctl import Cam  # noqa: E402

MM = 0.001
ARMS = ("L", "R")


class NeedTeacher(Exception):
    def __init__(self, kind, phase, reason, payload=None):
        super().__init__(f"{kind} at {phase}: {reason}")
        self.kind, self.phase, self.reason, self.payload = kind, phase, reason, payload or {}


def Rz(deg):
    a = np.radians(deg)
    return np.array([[np.cos(a), -np.sin(a), 0], [np.sin(a), np.cos(a), 0], [0, 0, 1.0]])


def tilted_rot(arm, tilt_deg, turn_deg=0.0):
    """Gripper tilted outward from straight down by tilt_deg in the arm's own vertical plane, camera on top; the whole
    turned about the vertical by turn_deg. Columns: the tool's x, y, z axes. (tilt 0: straight down; 90: level.)"""
    o = np.array([1.0, 0, 0]) if arm == "L" else np.array([-1.0, 0, 0])
    t = np.radians(tilt_deg)
    z = o * np.sin(t) - np.array([0, 0, 1.0]) * np.cos(t)
    x = -o * np.cos(t) - np.array([0, 0, 1.0]) * np.sin(t)
    return Rz(turn_deg) @ np.stack([x, np.cross(z, x), z], axis=1)


def rl(R):
    return [[round(float(v), 5) for v in row] for row in np.asarray(R)]


def pl(p):
    return [round(float(v), 5) for v in p]


class Run:
    PHASES = []

    def __init__(self, D):
        self.D = Path(D)
        self.task = json.loads((self.D / "task.json").read_text())
        self.dims = self.task["known_dimensions_mm"]
        self.bench = self.dims["bench_top_height"] / 1000.0
        self.sp = self.D / "recipe_state.json"
        self.S = json.loads(self.sp.read_text()) if self.sp.exists() else {"done": [], "log": [], "vlm_calls": 0, "vlm_secs": 0.0, "teacher": [], "who": {}}
        ta = self.D / "teacher_answers.json"
        self.answers = json.loads(ta.read_text()) if ta.exists() else {}

    # ------------------------------------------------------------------ the episode
    def next_k(self):
        k = 0
        while (self.D / f"cmd_{k:04d}.json").exists():
            k += 1
        return k

    def send(self, cmd, timeout=1800):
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
        """Send moves; returns (picture number, reply, the first failed move's result or None)."""
        k, r = self.send({"op": "moves", "moves": list(moves)})
        bad = [x for x in r["results"] if not x.get("ok")]
        return k, r, (bad[0] if bad else None)

    def reply(self, k):
        return json.loads((self.D / f"out_{int(k):04d}.json").read_text())

    def img(self, k, c):
        return self.D / f"obs_{int(k):04d}_{c}W.png"

    def cam(self, k, c):
        return Cam(self.reply(k)["state"]["cameras"][c + "W"])

    def depth(self, k, c):
        return cv2.imread(str(self.D / f"obs_{int(k):04d}_{c}D.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.0001

    def arm(self, r, a):
        return r["state"]["arms"][a]

    def grip(self, r, a):
        g = r["state"]["arms"][a]["gripper"]
        return g["between_jaw_faces_mm"], g["finger_push_N"][0]

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        self.sp.write_text(json.dumps(self.S, indent=1))

    def log(self, phase, msg, **kw):
        self.S["log"].append({"t": round(time.time(), 1), "phase": phase, "msg": msg, **kw})
        print(f"[{phase}] {msg}", kw if kw else "", flush=True)
        self.save()

    # ------------------------------------------------------------------ the blank the small model fills
    def points(self, phase, k, c, names):
        """Where are these in camera c's picture k? The teacher's answer for that picture if there is one, else the small model's."""
        key = f"{k}{c}"
        got = {}
        ans = self.answers.get("points", {}).get(key, {})
        for n in names:
            if n in ans:
                got[n] = tuple(ans[n]) if ans[n] else None
        rest = [n for n in names if n not in got]
        who = "teacher" if not rest else ("both" if got else "small")
        if rest:
            cache = self.S.setdefault("vlm_answers", {})
            if key not in cache or any(n not in cache[key] for n in rest):
                r = vlmc.point(self.img(k, c), "twoarm", names)
                self.S["vlm_calls"] += 1
                self.S["vlm_secs"] += r["secs"]
                cache.setdefault(key, {}).update({n: (None if p is None else [round(p[0], 1), round(p[1], 1)]) for n, p in r["points"].items()})
            for n in rest:
                got[n] = tuple(cache[key][n]) if cache[key].get(n) else None
        self.S["who"].setdefault(phase, {})[key] = who
        self.save()
        return got, who

    def ask_teacher(self, phase, k, c, names, reason):
        """A check failed on the answer for one picture: hand that one question to the teacher."""
        if all(n in self.answers.get("points", {}).get(f"{k}{c}", {}) for n in names):
            raise NeedTeacher("takeover", phase, f"the check failed on the teacher's own points as well ({reason})")
        raise NeedTeacher("point", phase, reason, {"k": k, "cam": c, "features": names, "picture": str(self.img(k, c))})

    # ------------------------------------------------------------------ run
    def run(self):
        for name in self.PHASES:
            if name in self.S["done"]:
                continue
            try:
                getattr(self, name)()
            except NeedTeacher as nt:
                rec = {"kind": nt.kind, "phase": nt.phase, "reason": nt.reason, **nt.payload, "commands_so_far": self.next_k()}
                self.S["teacher"].append(rec)
                self.save()
                (self.D / "need_teacher.json").write_text(json.dumps(rec, indent=1))
                print("NEED TEACHER:", json.dumps(rec), flush=True)
                return 3
            self.S["done"].append(name)
            self.save()
        self.send({"op": "quit"})
        print("RECIPE DONE", json.dumps({"vlm_calls": self.S["vlm_calls"], "teacher_calls": len(self.S["teacher"]), "commands": self.next_k()}), flush=True)
        return 0


def main(cls):
    sys.exit(cls(Path(sys.argv[1])).run())
