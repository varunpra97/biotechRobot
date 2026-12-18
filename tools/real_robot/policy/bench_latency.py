"""How long one question to the local model takes, stage by stage. Moves nothing. Needs only numpy and OpenCV,
so it runs on the robot's computer too (that is where the network part is real).

    python3 bench_latency.py --url http://<GPU computer>:8770 [--n 200] [--episode <episode folder>] [--full]

Asks the model --n times in a row over one open connection, like the driver does, and prints for each stage the
median, the 90th percentile and the worst, in milliseconds:
  pack      shrink and pack the two pictures on this computer
  round     from sending the question to having the answer
  server    the GPU computer's own share of that (unpack + model)
  network   round - server: the link there and back
  total     pack + round: how old the answer is when it arrives, counted from "picture in hand"
Pictures: every 5th picture of --episode if given, else made-up ones of the camera's size (the answers are then
"not trusted", which costs the same time). --full also times the old way of sending full-size pictures.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from client import PolicyClient


def pictures(a, cam):
    if a.episode:
        import episodes as E
        ep = E.load(Path(a.episode))
        idx = list(range(0, len(ep["t"]), 5))[:a.n]
        return [(E.read_rgb(Path(a.episode), i), E.read_depth(Path(a.episode), i), ep["q"][i]) for i in idx], ep["meta"]["task"]
    import cv2
    rng = np.random.default_rng(0)
    out = []
    for _ in range(8):                      # blurred noise packs to about the size of a real picture
        rgb = cv2.GaussianBlur(rng.integers(0, 255, (cam["height"], cam["width"], 3), np.uint8), (0, 0), 3)
        depth = cv2.GaussianBlur(rng.integers(1500, 4500, (cam["height"], cam["width"]), np.uint16), (0, 0), 5)
        out.append((rgb, depth, np.zeros(7, np.float32)))
    return out, None


def run(client, pics, task, n):
    rows = []
    for i in range(n + 5):
        rgb, depth, q = pics[i % len(pics)]
        r = client.act(rgb, depth, q, task)
        if i >= 5:                           # the first calls open the connection and warm things up
            rows.append((r["pack_ms"], r["round_ms"], r["ms"], r["round_ms"] - r["ms"], r["pack_ms"] + r["round_ms"]))
    return np.array(rows)


def show(title, rows):
    print(title)
    for k, name in enumerate(("pack", "round", "server", "network", "total")):
        v = rows[:, k]
        print(f"   {name:8s} median {np.median(v):6.1f}   90th {np.percentile(v, 90):6.1f}   worst {v.max():6.1f}  ms")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--url", required=True)
    ap.add_argument("--token", default="")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--episode", default=None)
    ap.add_argument("--full", action="store_true")
    a = ap.parse_args()
    client = PolicyClient(a.url, a.token, timeout_s=5.0)
    h = client.health()
    if not h.get("model"):
        sys.exit("the GPU computer has no model loaded")
    pics, task = pictures(a, h["camera"])
    task = task if task in h["tasks"] else h["tasks"][0]
    print(f"model {h['model']}, {len(pics)} pictures of {pics[0][0].shape[1]}x{pics[0][0].shape[0]}, {a.n} questions, "
          f"model picture size {h.get('img_hw', 'not told (older server): full-size pictures are sent')}")
    show("small pictures (the driver's way):", run(client, pics, task, a.n))
    if a.full:
        show("full-size pictures (the old way):", run(PolicyClient(a.url, a.token, timeout_s=5.0, small=False), pics, task, a.n))


if __name__ == "__main__":
    main()
