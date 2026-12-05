"""Pictures of a fresh layout for teaching the small model: start the simulator, send the camera round a tour of poses,
touch nothing, quit. No model looks at anything here; a teacher (Fable) later says where things are in one or two
of the pictures and labels.py spreads that to the rest through the depth.

The tour's poses come from the Fable-only drivers' notes (the views they found useful), jittered per layout so that no
two layouts are seen from the same places. Poses the arm refuses are skipped.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/capture.py usb|tube <name> --seed N
"""
from __future__ import annotations

import json
import sys

import numpy as np

import ctl


def tour(task, desk, rng):
    j = lambda s: float(rng.uniform(-s, s))
    T = []
    if task == "usb":
        # over and in front of where the block has stood, tool x pointing various ways (the camera is on the tool's -x side)
        for yaw, h in ((180, 45), (180, 70), (150, 60), (210, 60), (90, 80), (-90, 80)):
            a = np.radians(yaw + j(12))
            T.append({"to": [-0.095 + j(0.02), 0.40 + j(0.02), desk + (h + j(8)) * 1e-3], "rot": ctl.rot_list(ctl.rot_down([np.cos(a), np.sin(a)])), "joints": True})
        # over where the plug has lain
        for yaw, h in ((180, 24), (180, 60), (160, 90), (200, 40), (0, 60), (90, 70)):
            a = np.radians(yaw + j(15))
            T.append({"to": [0.045 + j(0.03), 0.36 + j(0.025), desk + (h + j(6)) * 1e-3], "rot": ctl.rot_list(ctl.rot_down([np.cos(a), np.sin(a)])), "joints": True})
        # from further off
        for xy in ((0.0, 0.37), (-0.03, 0.33), (0.02, 0.42)):
            a = np.radians(-90 + j(25))
            T.append({"to": [xy[0] + j(0.02), xy[1] + j(0.02), desk + (105 + j(15)) * 1e-3], "rot": ctl.rot_list(ctl.rot_down([np.cos(a), np.sin(a)])), "joints": True})
    else:
        # the drivers' overview postures (gripper tilted 45 degrees outward), swung to the bench and over the rotor
        for j1 in (0.0, -0.35, -0.75, -1.0, -1.2):
            T.append({"q": [j1 + j(0.08), 1.0864 + j(0.05), 1.197 + j(0.05), -0.896 + j(0.08), j(0.25), j(0.3)]})
        # straight down over where the stand has stood
        for yaw, h in ((160, 120), (110, 120), (200, 95), (250, 110), (160, 80)):
            a = np.radians(yaw + j(20))
            T.append({"to": [-0.02 + j(0.03), 0.39 + j(0.025), desk + (h + j(8)) * 1e-3], "rot": ctl.rot_list(ctl.rot_down([np.cos(a), np.sin(a)])), "joints": True})
        # nearer the rotor, from above
        for j1, j4 in ((-1.0, -1.05), (-0.85, -1.0), (-1.15, -1.0)):
            T.append({"q": [j1 + j(0.05), 1.0864 + j(0.04), 1.197 + j(0.04), j4 + j(0.05), j(0.2), j(0.4)]})
    return T


def main():
    task, name = sys.argv[1], sys.argv[2]
    seed = int(sys.argv[sys.argv.index("--seed") + 1])
    busy, why = ctl.gpu_busy()
    if busy and "--force" not in sys.argv:
        sys.exit("GPU busy: " + why)
    p, D = ctl.start_server(task, name, seed, idle_s=600)
    ep = ctl.Episode(D)
    rng = np.random.default_rng(7919 * seed + 1)
    views = []
    k, r = ep.look()
    views.append({"k": k, "ok": True, "what": "start"})
    for mv in tour(task, ep.desk, rng):
        k, r = ep.moves([mv, {"wait": 0.5}])
        ok = all(x.get("ok") for x in r["results"])
        views.append({"k": k, "ok": ok, "move": mv})
    (D / "views.json").write_text(json.dumps({"seed": seed, "views": views}, indent=1))
    ep.send({"op": "quit"})
    p.wait(timeout=120)
    print(name, "pictures:", sum(v["ok"] for v in views), "of", len(views))


if __name__ == "__main__":
    main()
