"""Replay the recorded commands of a finished episode in a fresh simulator, to get its wrist-camera video.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/replay5.py <task> <episode> <seed>

The first Fable episodes were recorded before the wrist-only rule and have no wrist video of their own. This sends
the same commands, in the same order, to a simulator started on the same seed. The replay goes to
data/twoarm/_replays/<task>/<episode>/ (video in _replays/<task>/_videos/), apart from the counted episodes.
It then says how far the replay's wrist pictures are from the original's, and what the simulator scored.
Nobody decides anything here: no model, no recipe, no reading of simulator truth.
"""
from __future__ import annotations

import json
import os
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
HERE = Path(__file__).resolve().parent


def main():
    task, ep, seed = sys.argv[1], sys.argv[2], int(sys.argv[3])
    src = ROOT / "data" / "twoarm" / task / "episodes" / ep
    dst = ROOT / "data" / "twoarm" / "_replays" / task / ep
    if dst.exists():
        sys.exit(f"{dst} exists already")
    cmds = []
    while (src / f"cmd_{len(cmds):04d}.json").exists():
        cmds.append(json.loads((src / f"cmd_{len(cmds):04d}.json").read_text()))
    assert cmds and cmds[-1].get("op") == "quit", "the recorded episode does not end in quit"
    dst.parent.mkdir(parents=True, exist_ok=True)
    (dst.parent / "_logs").mkdir(exist_ok=True)
    log = open(dst.parent / "_logs" / f"{ep}.log", "w")
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    sim = subprocess.Popen([str(ROOT / ".venv-isaac" / "Scripts" / "python.exe"), str(HERE / "server.py"), "--out", str(dst),
                            "--seed", str(seed), "--task", task, "--idle_s", "1800"], stdout=log, stderr=subprocess.STDOUT, env=env,
                           cwd=str(HERE.parents[1]))
    for k, c in enumerate(cmds):
        t0 = time.time()
        while k == 0 and not dst.exists():
            if sim.poll() is not None or time.time() - t0 > 600:
                sys.exit("the simulator did not start")
            time.sleep(1)
        (dst / f"cmd_{k:04d}.json").write_text(json.dumps(c))
        if c.get("op") == "quit":
            break
        out = dst / f"out_{k:04d}.json"
        while not out.exists():
            if sim.poll() is not None:
                sys.exit(f"the simulator ended at command {k}")
            if time.time() - t0 > 1800:
                sim.kill()
                sys.exit(f"no reply to command {k} within 30 min")
            time.sleep(0.3)
        time.sleep(0.2)
        a = json.loads((src / f"out_{k:04d}.json").read_text())
        b = json.loads(out.read_text())
        same = [r.get("ok") for r in a.get("results", [])] == [r.get("ok") for r in b.get("results", [])]
        diffs = []
        for cam in ("LW", "RW"):
            pa, pb = cv2.imread(str(src / f"obs_{k:04d}_{cam}.png")), cv2.imread(str(dst / f"obs_{k:04d}_{cam}.png"))
            diffs.append(None if pa is None or pb is None or pa.shape != pb.shape else round(float(np.abs(pa.astype(np.int16) - pb).mean()), 2))
        print(f"cmd {k:2d} {str(c)[:70]:70s} sim_t {a['state'].get('sim_time_s')} / {b['state'].get('sim_time_s')}  mean picture difference L,R: {diffs}  same ok flags: {same}", flush=True)
    sim.wait(timeout=300)
    pj = dst.parent / "_private" / "episodes.jsonl"
    rows = [json.loads(l) for l in pj.read_text().splitlines() if l.strip()] if pj.exists() else []
    mine = [r for r in rows if r.get("dir") == ep]
    print("replay scored:", json.dumps(mine[-1]) if mine else "NOTHING")
    orig = [json.loads(l) for l in (src.parent / "_private" / "episodes.jsonl").read_text().splitlines() if l.strip()]
    orig = [r for r in orig if r.get("dir") == ep]
    print("original scored:", json.dumps(orig[-1]) if orig else "NOTHING")


if __name__ == "__main__":
    main()
