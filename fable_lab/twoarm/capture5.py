"""A picture tour of one fresh layout with both wrist cameras, touching nothing: for teaching the small model where
things are. Start the server on a task first (any seed), then:

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/capture5.py <episode dir> [--seed N]

Every pose here is one a Fable driver has already stood an arm in, in that task's layout, without touching anything
(the drivers' notes), turned or shifted a little so that no two tours are alike. Nothing is gripped or pushed, so every
thing in the scene stays where it stood: a mark made in one picture can be carried to all the others through depth
(labels5.py). The tour knows nothing about where any object is.
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

D = Path(sys.argv[1])
SEED = int(sys.argv[sys.argv.index("--seed") + 1]) if "--seed" in sys.argv else 0
rng = np.random.default_rng(SEED + 31)
TJ = json.loads((D / "task.json").read_text())
task = TJ["task"]
START = {n: TJ["start"]["arms"][n]["joints"] for n in ("L", "R")}     # the start posture: tilted 30 degrees outward, 0.22 m out, 0.16 m up
AX = {"L": np.array([-0.45, 0.42]), "R": np.array([0.45, 0.42])}
OVER = [0.8052, 0.8883, -0.083, 0.0, 0.0]            # the drivers' overview posture: gripper level, 0.364 m out, z 1.307, camera 30 degrees down


def send(moves):
    k = 0
    while (D / f"cmd_{k:04d}.json").exists():
        k += 1
    (D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "moves", "moves": moves}))
    out = D / f"out_{k:04d}.json"
    while not out.exists():
        time.sleep(0.3)
    time.sleep(0.2)
    r = json.loads(out.read_text())
    bad = [x.get("error", "") for x in r["results"] if not x.get("ok")]
    print(f"k={k}", "ok" if not bad else "REFUSED: " + bad[0][:90], flush=True)
    return k, not bad


def tilted(arm, x, y, z, tilt_deg):
    """An arm's gripper tilted outward from straight down, camera on top, on the line between the arms: (to, rot)."""
    o = np.array([1.0, 0, 0]) if arm == "L" else np.array([-1.0, 0, 0])
    t = math.radians(tilt_deg)
    zz = o * math.sin(t) - np.array([0, 0, 1.0]) * math.cos(t)
    xx = -o * math.cos(t) - np.array([0, 0, 1.0]) * math.sin(t)
    R = np.stack([xx, np.cross(zz, xx), zz], axis=1)
    return {"arm": arm, "to": [round(x, 4), round(y, 4), round(z, 4)], "rot": R.round(5).tolist(), "joints": True}


def level(arm, p, heading_deg):
    """Gripper level, pointing along a heading (degrees from +x toward +y), camera on top."""
    h = math.radians(heading_deg)
    zz = np.array([math.cos(h), math.sin(h), 0.0])
    xx = np.array([0.0, 0.0, -1.0])
    R = np.stack([xx, np.cross(zz, xx), zz], axis=1)
    return {"arm": arm, "to": [round(float(v), 4) for v in p], "rot": R.round(5).tolist(), "joints": True}


def j(s):
    return float(rng.uniform(-s, s))


views = []
# 1. overviews: each arm turns its first joint with the overview posture (free air everywhere it sweeps).
#    Arm R stays clear of the controller's stand (which is behind it, at its joint 1 near 2.1).
for q1 in (-1.5708, -1.05, -0.5, 0.0, 0.6, 1.2):
    views.append([{"arm": "L", "q": [round(q1 + j(0.12), 4)] + OVER}])
for q1 in (1.42, 0.95, 0.45, 0.0, -0.6, -1.2):
    views.append([{"arm": "R", "q": [round(q1 + (j(0.12) if q1 < 1.3 else -abs(j(0.08))), 4)] + OVER}])
both_home = [{"arm": "L", "q": [0.0] + OVER}, {"arm": "R", "q": [0.0] + OVER}]
# 1b. low looks: the start posture (camera looking steeply down, 0.26 m above the bench) turned about the first joint
#     toward the bench's front, where things stand that are not being worked on. Arm L's front is +q1, arm R's is -q1.
for a in (0.45, 0.85, 1.25):
    views.append([{"arm": "L", "q": [round(a + j(0.12), 4)] + START["L"][1:]}])
for a in (-0.45, -0.85, -1.25):
    views.append([{"arm": "R", "q": [round(a + j(0.12), 4)] + START["R"][1:]}])
views.append([{"arm": "L", "q": START["L"]}, {"arm": "R", "q": START["R"]}])
# 2. nearer looks, by layout
if "incubator" in task[:60] or "CO2" in task[:60]:
    views.append([level("L", (-0.45 + j(0.02), 0.80 + j(0.015), 1.15 + j(0.02)), 90.0 + j(4.0))])
    views.append([level("L", (-0.43 + j(0.02), 0.78 + j(0.015), 1.22 + j(0.02)), 90.0 + j(6.0))])
    views.append([{"arm": "L", "q": [-1.5708, 0.8052, 0.8883, -0.083, 0.0, 0.0]}])
elif "wrapper" in task:                                   # the rack with the pipette stands on the line: stay off it
    views.append([level("L", (-0.28 + j(0.015), 0.42 + j(0.015), 1.30 + j(0.015)), 0.0 + j(4.0))])
    views.append([tilted("L", -0.25 + j(0.01), 0.42, 1.25 + j(0.015), 60.0)])
    views.append([tilted("R", 0.15 + j(0.015), 0.42, 1.22 + j(0.015), 45.0)])
    views.append(both_home)
else:                                                     # low things on the line (flask, tube stand): look straight down on them
    for dx, dz in ((0.0, 0.0), (j(0.03), j(0.02)), (j(0.03), 0.04 + j(0.02))):
        views.append([tilted("L", -0.15 + dx, 0.42, 1.06 + dz, 30.0), tilted("R", 0.08 - dx, 0.42, 1.06 + dz, 30.0)])
    views.append(both_home)
# 3. the pipetting station behind arm R (controller in its stand, the two bottles), from both arms
views.append([level("R", (0.522 + j(0.01), 0.552 + j(0.01), 1.35 + j(0.01)), 59.9 + j(3.0))])
views.append([level("R", (0.40 + j(0.02), 0.66 + j(0.02), 1.33 + j(0.015)), 97.0 + j(5.0))])
views.append([level("L", (-0.096 + j(0.02), 0.698 + j(0.02), 1.30 + j(0.01)), 38.2 + j(3.0))])
views.append([level("L", (0.057 + j(0.015), 0.7765 + j(0.015), 1.25 + j(0.01)), 35.0 + j(3.0))])
views.append(both_home)

log = []
for mv in views:
    k, ok = send(mv)
    log.append({"k": k, "ok": ok, "moved": sorted({m["arm"] for m in mv}), "moves": mv})
(D / "views.json").write_text(json.dumps({"seed": SEED, "views": log}, indent=1))
k = 0
while (D / f"cmd_{k:04d}.json").exists():
    k += 1
(D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "quit"}))
print("TOUR DONE", len(log), "views,", sum(1 for v in log if not v["ok"]), "refused", flush=True)
