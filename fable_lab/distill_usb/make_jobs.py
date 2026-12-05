"""Write label_job.json (which six pictures the teacher marks) into each captured folder that has none."""
import json
import sys

import simctl

for D in sorted(simctl.EPISODES.glob(sys.argv[1] if len(sys.argv) > 1 else "cap_*")):
    if not (D / "views.json").exists() or (D / "label_job.json").exists():
        continue
    V = {v["tag"]: v["k"] for v in json.loads((D / "views.json").read_text())["views"] if v["ok"]}
    pick = lambda names: [V[n] for n in names if n in V][:2]
    job = {"plug": pick(["plug0", "plug3", "plug1", "plug5"]), "block": pick(["block0", "block1", "block2", "block4"]), "open": pick(["open0", "open2", "open1", "open3"])}
    (D / "label_job.json").write_text(json.dumps(job))
    print(D.name, job)
