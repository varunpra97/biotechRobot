"""After the episodes: what really happened (the only program that reads the hidden truth), next to who drove.

    python score.py usb|tube [name or glob ...]        one JSON line per episode
"""
import json
import sys

import ctl


def one(scene, D):
    truth = {}
    f = ctl.episodes(scene) / "_private" / "episodes.jsonl"
    if f.exists():
        for line in f.read_text().splitlines():
            r = json.loads(line)
            if r.get("dir") == D.name:
                truth = r
    row = {"episode": D.name, "commands_total": truth.get("commands"), "true_success": truth.get("success")}
    row.update({k: v for k, v in truth.items() if k not in ("dir", "commands", "success", "events", "task", "sim_time_s")})
    sp = D / "recipe_state.json"
    if sp.exists():
        S = json.loads(sp.read_text())
        t = S.get("teacher", [])
        row.update({"small_model_calls": S.get("vlm_calls", 0), "small_model_secs": round(S.get("vlm_secs", 0.0), 1),
                    "teacher_point_calls": sum(1 for x in t if x["kind"] == "point"), "teacher_takeovers": sum(1 for x in t if x["kind"] == "takeover"),
                    "teacher_reasons": [f"{x['kind']} @ {x['phase']}: {x['reason']}" for x in t], "phases_done_by_recipe": S.get("done", []), "recipe_verdict": S.get("verdict"),
                    "commands_before_takeover": next((x["commands_so_far"] for x in t if x["kind"] == "takeover"), None)})
    else:
        row["driver"] = "Fable alone"
    return row


if __name__ == "__main__":
    scene = sys.argv[1]
    for pat in (sys.argv[2:] or ["*"]):
        for D in sorted(ctl.episodes(scene).glob(pat)):
            if (D / "task.json").exists():
                print(json.dumps(one(scene, D)))
