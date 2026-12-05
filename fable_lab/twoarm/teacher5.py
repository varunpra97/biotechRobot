"""After the teacher (Fable) has answered a point call of a two-arm recipe: copy its answers for the picture the recipe
asked about from the episode's points.jsonl ({"k", "cam", "name", "uv"}; "uv": null = not in this picture) into
teacher_answers.json, where the recipe looks when it is run again.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/teacher5.py <episode dir>

Prints what it took. Exits 1 if the teacher has not answered every thing that was asked.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import labels5


def main():
    D = Path(sys.argv[1])
    need = json.loads((D / "need_teacher.json").read_text())
    if need["kind"] != "point":
        sys.exit("the recipe asked for a takeover, not a point")
    k, cam, want = int(need["k"]), need["cam"], list(need["features"])
    got = {}
    pj = D / "points.jsonl"
    for line in (pj.read_text(encoding="utf-8").splitlines() if pj.exists() else []):
        if not line.strip():
            continue
        r = json.loads(line)
        f = labels5.canon(r["name"])
        if r.get("k") is not None and int(r["k"]) == k and r.get("cam") == cam and f in want:
            got[f] = r["uv"]                                           # the last line for a thing wins
    missing = [f for f in want if f not in got]
    if missing:
        sys.exit(f"no answer yet for {missing} in picture {k} of camera {cam}")
    p = D / "teacher_answers.json"
    A = json.loads(p.read_text()) if p.exists() else {}
    A.setdefault("points", {}).setdefault(f"{k}{cam}", {}).update(got)
    p.write_text(json.dumps(A, indent=1))
    print(json.dumps({"k": k, "cam": cam, "answers": got}))


if __name__ == "__main__":
    main()
