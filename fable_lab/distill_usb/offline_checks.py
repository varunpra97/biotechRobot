"""How many of an episode's pictures would have gone to the teacher with a DIFFERENT small model (e.g. the untrained one)?

Takes finished recipe episodes, asks the other model (a second vlm_server on --port) the same questions about the same
pictures, and applies the recipe's own acceptance checks. No teacher is called and nothing is driven: it is a count of
how many point calls that model would have cost at the least (an episode driven by it would then take other pictures).

    python offline_checks.py --port 8764 "ev1_*"
"""
import json
import sys

import numpy as np

import recipe
import simctl
import vlmc

MM = 0.001
port = int(sys.argv[sys.argv.index("--port") + 1])
tot = []
for pat in [a for a in sys.argv[1:] if not a.startswith("--") and not a.isdigit()]:
    for D in sorted(simctl.EPISODES.glob(pat)):
        S = json.loads((D / "recipe_state.json").read_text())
        if "socket" not in S or "plug" not in S:
            continue
        R = recipe.Run(D)
        desk = R.desk
        n = np.array([*S["socket"]["normal"], 0.0])
        op = np.array(S["socket"]["opening"])
        tip = np.array(S["plug"]["tip_dir"])
        fails, asked = [], 0

        def ask(k, names):
            r = vlmc.point(R.ep.img_path(k, "W"), names, port=port)
            return {m: (tuple(p) if p else None) for m, p in r["points"].items()}

        # first look
        k = S["rough"]["k"]
        pts = ask(k, ["plug_grip", "plug_tip", "plug_cable", "block_top", "opening"])
        asked += 1
        blk, why_b = R.fit_block("x", k, pts)
        grip, why_g = R.fit_grip("x", k, pts)
        c = R.ep.cam(k)
        bad = why_b or why_g
        if not bad:
            if pts.get("opening") is None or np.linalg.norm(c.project(op)[0] - np.array(pts["opening"])) > 25:
                bad = "opening point not on the right face"
            elif np.array(grip["tip_dir"]) @ tip < 0:
                bad = "plug taken the wrong way round"
        if bad:
            fails.append(("first look", bad))
        for tag, v in S["socket_views"].items():
            if not v["ok"]:
                continue
            k, c = v["k"], R.ep.cam(v["k"])
            asked += 1
            if tag in ("a", "b", "g"):
                pts = ask(k, ["block_top", "opening"])
                blk, why = R.fit_block("x", k, pts)
                if blk is None:
                    fails.append((f"socket view {tag}", why))
                elif pts.get("opening") is None or np.linalg.norm(c.project(op)[0] - np.array(pts["opening"])) > 30:
                    fails.append((f"socket view {tag}", "opening point not on the face"))
            else:
                pts = ask(k, ["opening"])
                if pts.get("opening") is None or np.linalg.norm(c.project(op)[0] - np.array(pts["opening"])) > 40:
                    fails.append((f"socket view {tag}", "opening point not where the opening is"))
        for tag, v in S["plug_views"].items():
            asked += 1
            pts = ask(v["k"], ["plug_grip", "plug_tip", "plug_cable"])
            f, why = R.fit_grip("x", v["k"], pts, tip_hint=tip)
            if f is None:
                fails.append((f"plug view {tag}", why))
        row = {"episode": D.name, "pictures_asked": asked, "would_go_to_teacher": len(fails), "which": fails}
        tot.append(row)
        print(json.dumps(row), flush=True)
print("TOTAL", json.dumps({"episodes": len(tot), "pictures": sum(r["pictures_asked"] for r in tot), "to_teacher": sum(r["would_go_to_teacher"] for r in tot)}))
