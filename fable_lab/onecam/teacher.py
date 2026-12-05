"""After the teacher (Fable) has answered a point call: copy its answers for the picture the recipe asked about from the
episode's points.jsonl into teacher_answers.json, where the recipe looks when it is run again.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/teacher.py usb|tube <episode>

Prints what it took. Exits 1 if the teacher has not answered every thing that was asked.
"""
from __future__ import annotations

import json
import sys

import ctl
import labels


def main():
    task, name = sys.argv[1], sys.argv[2]
    D = ctl.episodes(task) / name
    need = json.loads((D / "need_teacher.json").read_text())
    if need["kind"] != "point":
        sys.exit("the recipe asked for a takeover, not a point")
    k, want = int(need["k"]), list(need["features"])
    got = {}
    for line in (D / "points.jsonl").read_text().splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        f = labels.canon(task, r["name"])
        if int(r["k"]) == k and f in want:
            got[f] = r["uv"]                                           # the last line for a thing wins
    missing = [f for f in want if f not in got]
    if missing:
        sys.exit(f"no answer yet for {missing} in picture {k}")
    p = D / "teacher_answers.json"
    A = json.loads(p.read_text()) if p.exists() else {}
    A.setdefault("points", {}).setdefault(str(k), {}).update(got)
    p.write_text(json.dumps(A, indent=1))
    print(json.dumps({"k": k, "answers": got}))


if __name__ == "__main__":
    main()
