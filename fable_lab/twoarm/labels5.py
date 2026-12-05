"""Labels for the small model from a picture tour of the two-arm scene (capture5.py), in which nothing was touched.

The teacher (Fable) marks each thing ONCE, in the picture of the tour where it shows best (points.jsonl in the tour's
folder: {"k", "cam", "name", "uv"}, or "uv": null with no k for a thing that is nowhere to be seen in this layout).
Each mark is given a 3-D place from that camera's depth picture; since nothing moved, that place is the thing's
place in every other picture of the tour, from either camera. For each picture it is then one of:
  in view      the place falls inside the picture and the depth there agrees with the camera's distance to it
  not in view  it falls outside the picture, or something nearer stands in front of it          -> null
  unknown      inside, but no depth reading, or small and too far to be sure                       -> left out
Only the picture of an arm that moved for that view is used (the other arm's picture is a repeat).

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/labels5.py <task>/<episode glob> ...

Writes labels_all.json in each tour's folder: {"pictures": [{"img": "obs_0003_LW.png", "lab": {name: [u, v] or null}}], "report": {...}}.
No ground truth is read.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "twoarm"
F = json.loads((DATA / "features.json").read_text(encoding="utf-8"))["twoarm"]
SMALL = {"lid_tab": 0.40, "tube_lid": 0.55, "wrapper_lip": 0.60, "rack_clip": 0.60, "latch_knob": 0.9, "flask_cap": 0.75, "flask_neck_mouth": 0.75}   # beyond this distance: unknown


def canon(name):
    key = name.strip().lower().replace(" ", "_")
    return key if key in F["features"] else F.get("aliases", {}).get(name.strip().lower())


def cam_of(D, k, c):
    s = json.loads((D / f"out_{k:04d}.json").read_text())["state"]["cameras"][c + "W"]
    return np.array(s["pos"]), np.array(s["R"]), float(s["focal_px"]), s["size"]


def depth_of(D, k, c):
    return cv2.imread(str(D / f"obs_{k:04d}_{c}D.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * 0.0001


def build(D):
    views = json.loads((D / "views.json").read_text())["views"]
    marks, nowhere, bad = {}, set(), []
    for line in (D / "points.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        n = canon(r["name"])
        if n is None:
            bad.append(r["name"])
            continue
        if r.get("uv") is None:
            nowhere.add(n)
            continue
        k, c, (u, v) = int(r["k"]), r["cam"], r["uv"]
        p, R, f, (w, h) = cam_of(D, k, c)
        d = depth_of(D, k, c)
        ui, vi = int(round(u)), int(round(v))
        win = d[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
        good = win[win > 0]
        if len(good) < 8:
            bad.append(f"{r['name']}: no depth at its mark")
            continue
        z = float(np.percentile(good, 30))                              # a mark on a thing's edge: take the nearer readings
        marks[n] = p + R @ np.array([(u + 0.5 - w / 2) / f, (v + 0.5 - h / 2) / f, 1.0]) * z
        nowhere.discard(n)
    pics, n_in, n_out, n_unknown = [], 0, 0, 0
    for vw in views:
        if not vw["ok"]:
            break               # a refused view means an arm pressed on something: from here on the scene may have been moved
        k = vw["k"]
        for c in vw["moved"]:
            p, R, f, (w, h) = cam_of(D, k, c)
            d = depth_of(D, k, c)
            lab = {n: None for n in nowhere}
            for n, X in marks.items():
                q = R.T @ (X - p)
                if q[2] <= 0.05:
                    lab[n] = None
                    n_out += 1
                    continue
                u, v = w / 2 - 0.5 + f * q[0] / q[2], h / 2 - 0.5 + f * q[1] / q[2]
                if not (4 <= u < w - 4 and 4 <= v < h - 4):
                    lab[n] = None
                    n_out += 1
                    continue
                ui, vi = int(round(u)), int(round(v))
                win = d[max(0, vi - 3):vi + 4, max(0, ui - 3):ui + 4]
                good = win[win > 0]
                tol = max(0.006, 4.0 * q[2] * q[2] * 0.08 / (674.0 * 0.018))
                if q[2] > SMALL.get(n, 1.2) or len(good) < 8:
                    n_unknown += 1
                    continue
                near = float(np.percentile(good, 30))
                if abs(near - q[2]) <= tol or abs(float(np.median(good)) - q[2]) <= tol:
                    lab[n] = [round(float(u), 1), round(float(v), 1)]
                    n_in += 1
                elif near < q[2] - tol:
                    lab[n] = None                                       # something nearer is in front of it
                    n_out += 1
                else:
                    n_unknown += 1                                      # the depth there is BEHIND the thing: a thin thing missed, or a see-through one
            if lab:
                pics.append({"img": f"obs_{k:04d}_{c}W.png", "lab": lab})
    rep = {"marked": sorted(marks), "nowhere": sorted(nowhere), "not_understood": bad, "pictures": len(pics), "in_view": n_in, "not_in_view": n_out, "unknown": n_unknown,
           "in_view_per_thing": {n: sum(1 for q in pics if q["lab"].get(n)) for n in sorted(marks)}}
    (D / "labels_all.json").write_text(json.dumps({"pictures": pics, "report": rep}, indent=1))
    return rep


if __name__ == "__main__":
    for pat in sys.argv[1:]:
        task, glob = pat.split("/", 1)
        for D in sorted((DATA / task / "episodes").glob(glob)):
            if (D / "points.jsonl").exists() and (D / "views.json").exists():
                print(task, D.name, json.dumps(build(D)))
