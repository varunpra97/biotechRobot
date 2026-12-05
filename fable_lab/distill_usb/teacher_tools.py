"""Helpers the teacher (Fable) runs for a point call: an enlarged crop, and storing an answer.

A job file is a JSON list of entries {"picture": path, "features": [names], "answer_file": path, "key": "<k>_<cam>"}.
`put` merges the answer into the entry's answer_file as {"points": {key: {name: [u, v] or null}}} - the form recipe.py reads.
"""
import json
import sys
from pathlib import Path


def main():
    op = sys.argv[1]
    if op == "crop":
        import cv2
        pic, u, v, half = Path(sys.argv[2]), int(float(sys.argv[3])), int(float(sys.argv[4])), int(sys.argv[5])
        scale = int(sys.argv[6]) if len(sys.argv) > 6 else 4
        img = cv2.imread(str(pic))
        h, w = img.shape[:2]
        x0, y0 = max(0, min(w - 2 * half, u - half)), max(0, min(h - 2 * half, v - half))
        c = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        step = max(5, (2 * half // 8) // 5 * 5)
        for g in range(0, 2 * half + 1, step):
            cv2.line(c, (g * scale, 0), (g * scale, 10), (0, 0, 255), 1)
            cv2.line(c, (0, g * scale), (10, g * scale), (0, 0, 255), 1)
            cv2.putText(c, str(x0 + g), (g * scale + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(c, str(y0 + g), (12, g * scale + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        out = pic.with_name(pic.stem + "_crop.png")
        cv2.imwrite(str(out), c)
        print("wrote", out, "pixels x %d..%d, y %d..%d" % (x0, x0 + 2 * half, y0, y0 + 2 * half))
    elif op == "put":
        job = json.loads(Path(sys.argv[2]).read_text())
        e = job[int(sys.argv[3])]
        ans = json.loads(sys.argv[4])
        bad = [n for n in ans if n not in e["features"]] + [n for n in e["features"] if n not in ans]
        if bad:
            sys.exit(f"the answer must have exactly these names: {e['features']} (problem with {bad})")
        f = Path(e["answer_file"])
        d = json.loads(f.read_text()) if f.exists() else {"points": {}}
        d.setdefault("points", {})[e["key"]] = {n: (None if p is None else [float(p[0]), float(p[1])]) for n, p in ans.items()}
        f.write_text(json.dumps(d, indent=1))
        log = Path(sys.argv[2]).with_suffix(".done.jsonl")
        with open(log, "a") as fh:
            fh.write(json.dumps({"entry": int(sys.argv[3]), "key": e["key"], "picture": e["picture"]}) + "\n")
        print("stored", e["key"], "->", f, d["points"][e["key"]])


if __name__ == "__main__":
    main()
