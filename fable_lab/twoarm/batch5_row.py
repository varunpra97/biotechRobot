"""One status row for a finished batch episode: the simulator's private scoring + what the recipe recorded.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/batch5_row.py <task> <episode> <seed> <recipe> <help> <seconds>

Scoring only: nothing here feeds a driver.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]


def main():
    task, ep, seed, recipe, helped, secs = sys.argv[1:7]
    E = ROOT / "data" / "twoarm" / task / "episodes"
    judge = None
    pj = E / "_private" / "episodes.jsonl"
    for line in (pj.read_text(encoding="utf-8").splitlines() if pj.exists() else []):
        if line.strip():
            r = json.loads(line)
            if r.get("dir") == ep:
                judge = r
    S = {}
    sp = E / ep / "recipe_state.json"
    if sp.exists():
        S = json.loads(sp.read_text(encoding="utf-8"))
    row = {"task": task, "episode": ep, "seed": int(seed), "recipe": f"recipe_{recipe}.py", "help": helped,
           "minutes": round(int(secs) / 60, 1),
           "scored": judge is not None,
           "true_success": None if judge is None else bool(judge.get("success")),
           "commands": None if judge is None else judge.get("commands"),
           "small_model_calls": S.get("vlm_calls"),
           "recipe_phases_done": len(S.get("done", [])),
           "recipe_stops": [{"kind": t.get("kind"), "phase": t.get("phase"), "reason": str(t.get("reason"))[:300]} for t in S.get("teacher", [])],
           "recipe_believed_done": S.get("verdict") if "verdict" in S else None,
           "judge": None if judge is None else {k: v for k, v in judge.items() if k not in ("dir", "seed", "commands", "events", "task", "success")}}
    print(json.dumps(row))


if __name__ == "__main__":
    main()
