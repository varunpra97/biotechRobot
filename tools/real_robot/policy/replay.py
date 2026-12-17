"""Ask a trained model about recorded episodes, as the robot would, and compare with what the driver did (GPU computer).

    ../../../.venv-vlm/Scripts/python.exe replay.py --model <model folder> --episodes <folder> [--only NAME] [--every 5]

For every `every`-th step that training would keep: the model's answer from that step's picture and angles,
beside the commands the driver really sent over the next chunk. Prints, per episode: the error in degrees
(model beside "do not move"), how often the model would have been trusted, and the same along the episode in
ten parts, so it shows where in a task the model is good and where it would call Fable.

It moves nothing. An episode the model was trained on tells only that the model can repeat it; the number that
matters comes from an episode it has not seen.
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episodes as E
import policyio as pio
from model import Policy
from train import moving_steps, pose_targets


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", required=True)
    ap.add_argument("--episodes", required=True)
    ap.add_argument("--only", default=None)
    ap.add_argument("--every", type=int, default=5)
    a = ap.parse_args()
    pol = Policy(a.model)
    for d in E.list_episodes(a.episodes):
        if a.only not in (None, d.name):
            continue
        ep = E.load(d)
        m = ep["meta"]
        p = pose_targets(ep, "cmd")
        names = np.array(m["drivers"])[ep["driver"]]
        idx = np.flatnonzero(moving_steps(np.concatenate([p, ep["q"]], axis=1), m["rate_hz"], 0.5) & (names != "local"))
        pk, qk = p[idx], ep["q"][idx]
        rows = []
        for i in range(0, len(idx), a.every):
            f = int(idx[i])
            try:
                out = pol.act(E.read_rgb(d, f), E.read_depth(d, f), m["depth_scale"], qk[i], m["task"])
            except KeyError:
                print(f"{d.name}: the model does not know the task {m['task']!r}")
                rows = None
                break
            chunk = len(out["actions"])
            true = pk[np.minimum(i + 1 + np.arange(chunk), len(pk) - 1)]
            rows.append((i / len(idx), np.abs(out["actions"] - true)[:, pio.ARM].mean(), np.abs(qk[i] - true)[:, pio.ARM].mean(),
                         np.abs(out["actions"] - true)[:, pio.GRIPPER].mean(), np.abs(out["actions"] - true)[:, pio.ARM].max(),
                         out["trusted"], out["spread_deg"], out["unfamiliar"]))
        if not rows:
            continue
        r = np.array(rows, dtype=np.float64)
        print(f"{d.name}  task {m['task']!r}  success {m['success']}  {len(r)} steps asked")
        print(f"   arm error over the chunk: model {r[:, 1].mean():.2f} deg, do-not-move {r[:, 2].mean():.2f} deg; "
              f"worst joint at worst moment, median {np.median(r[:, 4]):.1f} deg, 90th percentile {np.percentile(r[:, 4], 90):.1f} deg; "
              f"gripper {r[:, 3].mean():.1f} deg")
        print(f"   trusted in {r[:, 5].mean():.0%} of steps; spread median {np.median(r[:, 6]):.2f} deg (limit {pol.limits['spread_deg']:.2f}), "
              f"unfamiliar median {np.median(r[:, 7]):.4f} (limit {pol.limits['unfamiliar']:.4f})")
        parts = []
        for k in range(10):
            s = r[(r[:, 0] >= k / 10) & (r[:, 0] < (k + 1) / 10)]
            parts.append(f"{s[:, 1].mean():.1f}/{s[:, 2].mean():.1f}/{s[:, 5].mean():.0%}" if len(s) else "-")
        print("   along the episode, model/do-not-move/trusted:", "  ".join(parts))


if __name__ == "__main__":
    main()
