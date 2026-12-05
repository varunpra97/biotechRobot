"""Labels for the small model from the Fable drivers' own episodes: the points a driver logged while working
(points.jsonl in the episode's folder: {"k", "cam", "name", "uv"}), for the names that are among the model's twelve
things. These are the working views (the flask held up, the knob behind the opened door, the handle from the other
arm's side) that a picture tour of an untouched bench does not have.

Things move in an episode, so nothing is carried from one picture to another: a picture gets only the points the
driver marked in it, and says nothing about the other things.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/eplabels5.py "<task>/<episode glob>" ...

Writes labels_all.json in each episode's folder, in labels5.py's format. No ground truth is read.
"""
from __future__ import annotations

import json
import sys

import labels5 as L

if __name__ == "__main__":
    for pat in sys.argv[1:]:
        task, glob = pat.split("/", 1)
        for D in sorted((L.DATA / task / "episodes").glob(glob)):
            if not (D / "points.jsonl").exists() or (D / "views.json").exists():
                continue                                    # a picture tour: labels5.py's business
            lab, other = {}, 0
            for line in (D / "points.jsonl").read_text(encoding="utf-8").splitlines():
                if not line.strip():
                    continue
                r = json.loads(line)
                n = L.canon(r["name"])
                if n is None or r.get("uv") is None or r.get("cam") not in ("L", "R"):
                    other += 1
                    continue
                img = f"obs_{int(r['k']):04d}_{r['cam']}W.png"
                if (D / img).exists():
                    lab.setdefault(img, {})[n] = [round(float(r["uv"][0]), 1), round(float(r["uv"][1]), 1)]      # a later mark of the same thing replaces the earlier
            pics = [{"img": i, "lab": q} for i, q in sorted(lab.items())]
            rep = {"pictures": len(pics), "points": sum(len(q["lab"]) for q in pics), "points_of_other_names": other,
                   "per_thing": {n: sum(1 for q in pics if n in q["lab"]) for n in sorted({n for q in pics for n in q["lab"]})}}
            (D / "labels_all.json").write_text(json.dumps({"pictures": pics, "report": rep}, indent=1))
            print(task, D.name, json.dumps(rep))
