"""What every recipe shares: the episode's state file, asking the small model where things are, handing a question or
the whole episode to the teacher (Fable) when a check fails, and resuming after the teacher has answered.

A recipe is the Fable-only drivers' skills file (data/onecam/<task>/skills.md) written once as a program with blanks.
  small model   fills the blanks: "where is X in this picture" (vlm_server.py)
  the recipe    turns those points into measurements with the depth picture and the stated sizes (geom.py), sends the
                moves the skills file prescribes, and checks each step with numbers the robot has itself
  Fable         is asked when a check fails: to answer the small model's question for one picture ("point"), or to
                finish the episode ("takeover")

A recipe never reads the true positions. It stops with exit code 3 after writing need_teacher.json; put the teacher's
answer into teacher_answers.json ({"points": {"<k>": {name: [u, v] or null}}}) or let the teacher finish the
episode, and run the same command again.
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2

import ctl
import vlmc

MM = 0.001


class NeedTeacher(Exception):
    def __init__(self, kind, phase, reason, payload=None):
        super().__init__(f"{kind} at {phase}: {reason}")
        self.kind, self.phase, self.reason, self.payload = kind, phase, reason, payload or {}


class Run:
    TASK = None
    PHASES = []

    def __init__(self, D):
        self.ep = ctl.Episode(D)
        self.D = Path(D)
        self.desk = self.ep.desk
        self.sp = self.D / "recipe_state.json"
        self.S = json.loads(self.sp.read_text()) if self.sp.exists() else {"done": [], "log": [], "vlm_calls": 0, "vlm_secs": 0.0, "teacher": [], "who": {}}
        ta = self.D / "teacher_answers.json"
        self.answers = json.loads(ta.read_text()) if ta.exists() else {}

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        self.sp.write_text(json.dumps(self.S, indent=1))

    def log(self, phase, msg, **kw):
        self.S["log"].append({"t": round(time.time(), 1), "phase": phase, "msg": msg, **kw})
        print(f"[{phase}] {msg}", kw if kw else "", flush=True)
        self.save()

    def gray(self, k):
        return cv2.imread(str(self.ep.img_path(k)), 0)

    def moves(self, moves):
        """Send moves; returns (picture number, reply, the first failed move's result or None)."""
        k, r = self.ep.moves(moves)
        bad = [x for x in r["results"] if not x.get("ok")]
        return k, r, (bad[0] if bad else None)

    # ------------------------------------------------------------------ the blank the small model fills
    def points(self, phase, k, names):
        """Where are these in picture k? The teacher's answer for this picture if there is one, else the small model's."""
        key = str(k)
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
                r = vlmc.point(self.ep.img_path(k), self.TASK, names)
                self.S["vlm_calls"] += 1
                self.S["vlm_secs"] += r["secs"]
                cache.setdefault(key, {}).update({n: (None if p is None else [round(p[0], 1), round(p[1], 1)]) for n, p in r["points"].items()})
            for n in rest:
                got[n] = tuple(cache[key][n]) if cache[key].get(n) else None
        self.S["who"].setdefault(phase, {})[key] = who
        self.save()
        return got, who

    def ask_teacher(self, phase, k, names, reason):
        """A check failed on the answer for picture k: hand that one question to the teacher."""
        if all(n in self.answers.get("points", {}).get(str(k), {}) for n in names):
            raise NeedTeacher("takeover", phase, f"the check failed on the teacher's own points as well ({reason})")
        raise NeedTeacher("point", phase, reason, {"k": k, "features": names, "picture": str(self.ep.img_path(k))})

    # ------------------------------------------------------------------ run
    def run(self):
        for name in self.PHASES:
            if name in self.S["done"]:
                continue
            try:
                getattr(self, name)()
            except NeedTeacher as nt:
                rec = {"kind": nt.kind, "phase": nt.phase, "reason": nt.reason, **nt.payload, "commands_so_far": self.ep.next_k()}
                self.S["teacher"].append(rec)
                self.save()
                (self.D / "need_teacher.json").write_text(json.dumps(rec, indent=1))
                print("NEED TEACHER:", json.dumps(rec), flush=True)
                return 3
            self.S["done"].append(name)
            self.save()
        self.ep.send({"op": "quit"})
        print("RECIPE DONE", json.dumps({"vlm_calls": self.S["vlm_calls"], "teacher_calls": len(self.S["teacher"]), "commands": self.ep.next_k()}), flush=True)
        return 0


def main(cls, scene):
    """recipe_<task>.py <episode name> [--seed N]: starts the simulator if the episode does not exist yet, then runs or resumes."""
    name = sys.argv[1]
    D = ctl.episodes(scene) / name
    if not (D / "task.json").exists():
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        busy, why = ctl.gpu_busy()
        if busy and "--force" not in sys.argv:
            sys.exit("GPU busy: " + why)
        ctl.start_server(scene, name, seed)
    sys.exit(cls(D).run())
