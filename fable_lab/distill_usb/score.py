"""After the episodes: who drove what, how often the teacher was called, and what really happened (the only place that
reads the hidden truth).

    python score.py <name or glob> ...        prints one JSON line per episode and a table
"""
import json
import sys

import simctl


def one(D):
    truth = {}
    f = simctl.EPISODES / "_private" / "episodes.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("dir") == D.name:
                truth = r
    row = {"episode": D.name, "seed": truth.get("seed"), "true_success": truth.get("success"), "depth_mm": truth.get("depth_mm"), "tip_side_mm": truth.get("tip_side_mm"),
           "tip_height_mm": truth.get("tip_height_mm"), "axis_error_deg": truth.get("axis_error_deg"), "commands_total": truth.get("commands")}
    sp = D / "recipe_state.json"
    if sp.exists():
        S = json.loads(sp.read_text())
        t = S.get("teacher", [])
        row.update({"small_model_calls": S.get("vlm_calls", 0), "small_model_secs": round(S.get("vlm_secs", 0.0), 1),
                    "teacher_point_calls": sum(1 for x in t if x["kind"] == "point"), "teacher_takeovers": sum(1 for x in t if x["kind"] == "takeover"),
                    "teacher_reasons": [f"{x['kind']} @ {x['phase']}: {x['reason']}" for x in t], "phases_done_by_recipe": S.get("done", []), "recipe_verdict": S.get("verdict"),
                    "commands_before_takeover": next((x["commands_so_far"] for x in t if x["kind"] == "takeover"), None),
                    "pictures_by": {ph: sorted(set(w.values())) for ph, w in S.get("who", {}).items()}})
    return row


if __name__ == "__main__":
    rows = []
    for pat in sys.argv[1:]:
        for D in sorted(simctl.EPISODES.glob(pat)):
            if (D / "task.json").exists():
                rows.append(one(D))
                print(json.dumps(rows[-1]))
