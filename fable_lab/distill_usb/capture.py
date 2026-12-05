"""Take a fixed tour of wrist-camera views of one seed's desk, for labelling (by Fable) and label propagation.

No model and no ground truth: the tour is the same list of gripper poses for every seed, placed around where
earlier drivers' notes (data/scene_v4/fable/notes.md) found the plug and the socket; the seed moves them by up to
25 mm / 15 mm, which the pictures cover. Nothing is touched: the gripper stays 50 mm or more above the desk.

    ../.venv-isaac/Scripts/python.exe fable_lab/distill_usb/capture.py <name> <seed> [--keep]

Writes data/distill_usb/episodes/<name>/ (the server's usual files) and views.json: for each view its command
number, what it was aimed at, and whether the move got there.
"""
from __future__ import annotations

import json
import sys

import numpy as np

import simctl
from simctl import rot_down, rot_list

DESK = 0.900
# rough places, from notes.md (insert_01): plug's grip about (0.07, 0.39), socket's opening about (-0.05, 0.40) facing +x
PLUG, SOCK = np.array([0.075, 0.385]), np.array([-0.06, 0.40])


def tour(rng):
    """(tag, tool point, tool-x direction) for each view. Tool points straight down in all of them."""
    V = []
    # over the plug, tool x from the tip toward the cable (+x): camera on the tip side, plug near the picture's middle
    for i, (dx, dy, h, yaw) in enumerate([(0, 0, 80, 0), (5, -15, 80, 12), (-10, 15, 70, -15), (15, 5, 60, 20), (-5, -5, 90, -8), (10, -10, 65, 5)]):
        a = np.radians(yaw + rng.uniform(-4, 4))
        p = PLUG + np.array([dx, dy]) * 1e-3 + rng.uniform(-0.006, 0.006, 2)
        V.append((f"plug{i}", [p[0], p[1], DESK + h * 1e-3], [np.cos(a), np.sin(a)]))
    # looking at the block's top and face from the plug's side: tool x toward -x (camera on the +x side, looking at the face)
    for i, (dx, dy, h, yaw) in enumerate([(-20, 0, 80, 180), (-10, 20, 75, 168), (-25, -20, 85, 192), (0, 10, 60, 175), (-30, 5, 70, 185)]):
        a = np.radians(yaw + rng.uniform(-4, 4))
        p = SOCK + np.array([dx, dy]) * 1e-3 + rng.uniform(-0.006, 0.006, 2)
        V.append((f"block{i}", [p[0], p[1], DESK + h * 1e-3], [np.cos(a), np.sin(a)]))
    # close on the opening: tool x INTO the socket (-x), tool point a little behind the face plane and beside the block, 50 mm up
    for i, (dx, side, h) in enumerate([(-8, 42, 50), (-8, 78, 50), (-8, -42, 50), (-5, -75, 50), (2, 60, 55), (-14, -58, 50)]):
        a = np.radians(180 + rng.uniform(-3, 3))
        p = SOCK + np.array([dx, side]) * 1e-3 + rng.uniform(-0.004, 0.004, 2)
        V.append((f"open{i}", [p[0], p[1], DESK + h * 1e-3], [np.cos(a), np.sin(a)]))
    return V


def main():
    name, seed = sys.argv[1], int(sys.argv[2])
    busy, why = simctl.gpu_busy()
    if busy and "--force" not in sys.argv:
        sys.exit("GPU busy: " + why)
    proc, D = simctl.start_server(name, seed)
    ep = simctl.Episode(D)
    rng = np.random.default_rng(1000 + seed)
    views = []
    k, r = ep.look()
    views.append({"k": k, "tag": "start", "ok": True})
    for tag, p, xd in tour(rng):
        mv = {"to": [round(float(v), 4) for v in p], "rot": rot_list(rot_down(xd)), "joints": True}
        k, r = ep.moves([mv, {"wait": 0.6}])
        ok = all(x.get("ok") for x in r["results"])
        if not ok:                                   # the same pose a half turn round is NOT the same view: skip it
            views.append({"k": k, "tag": tag, "ok": False, "error": r["results"][0].get("error", "")})
            continue
        views.append({"k": k, "tag": tag, "ok": True, "tool_point": r["state"]["arm"]["tool_point"]})
    (D / "views.json").write_text(json.dumps({"seed": seed, "views": views}, indent=1))
    if "--keep" not in sys.argv:
        ep.send({"op": "quit"})
        proc.wait(timeout=120)
    print("views:", sum(v["ok"] for v in views), "of", len(views), "->", D)


if __name__ == "__main__":
    main()
