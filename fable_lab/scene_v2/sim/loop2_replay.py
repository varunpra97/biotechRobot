"""Replay a finished episode's commands in a fresh simulator, to record it again (for example with all three
cameras in the video). Same seed, same commands in the same order; the outcome is scored again and printed next to
the original's, so a replay that did not reproduce the episode is visible.

    python loop2_replay.py <episode dir> <task> <seed> [--X 0.0] [--Z 1.25]
"""
import argparse
import json
import os
import shutil
import subprocess
import sys
import time
from pathlib import Path

ap = argparse.ArgumentParser()
ap.add_argument("episode")
ap.add_argument("task")
ap.add_argument("seed", type=int)
ap.add_argument("--X", default="0.0")
ap.add_argument("--Z", default="1.25")
a = ap.parse_args()
src = Path(a.episode).resolve()
dst = src.parent / (src.name + "_replay")
shutil.rmtree(dst, ignore_errors=True)
dst.mkdir(parents=True)
HERE = Path(__file__).resolve().parent
log = open(dst / "server.log", "w")
srv = subprocess.Popen([sys.executable, str(HERE / "loop2_server.py"), "--out", str(dst), "--seed", str(a.seed), "--task", a.task,
                        "--X", a.X, "--Z", a.Z, "--idle_s", "900"], stdout=log, stderr=subprocess.STDOUT, env=dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES"))
t0 = time.time()
while not (dst / "task.json").exists():
    if srv.poll() is not None or time.time() - t0 > 600:
        sys.exit("the simulator did not start")
    time.sleep(0.5)
k = 0
while (src / f"cmd_{k:04d}.json").exists():
    cmd = json.loads((src / f"cmd_{k:04d}.json").read_text())
    (dst / f"cmd_{k:04d}.json").write_text(json.dumps(cmd))
    if cmd.get("op") == "quit":
        break
    while not (dst / f"out_{k:04d}.json").exists():
        if srv.poll() is not None:
            sys.exit(f"the simulator stopped at command {k}")
        time.sleep(0.2)
    was = [r.get("ok") for r in json.loads((src / f"out_{k:04d}.json").read_text())["results"]]
    now = [r.get("ok") for r in json.loads((dst / f"out_{k:04d}.json").read_text())["results"]]
    if was != now:
        print(f"command {k}: moves ended differently in the replay: original {was}, replay {now}", flush=True)
    k += 1
else:
    (dst / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "quit"}))
srv.wait(timeout=300)
log.close()
priv = src.parent / "_private"
fin = lambda name: json.loads((priv / (name + ".jsonl")).read_text().splitlines()[-1]).get("final")
print("ORIGINAL", json.dumps(fin(src.name)))
print("REPLAY  ", json.dumps(fin(dst.name)))
