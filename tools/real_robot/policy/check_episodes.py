"""Look over recorded episodes before training: what is in them and what is wrong with them.

    python check_episodes.py EPISODES_FOLDER [--sheet OUT_FOLDER] [--only NAME] [--all]

For every episode: task, result, drivers, steps, the real rate, gaps (standstills the recorder left out), how
many steps training would keep, how far each joint moved, how far the arm trails its command, missing or
unreadable pictures, how much of the depth picture is valid. --sheet writes one picture per episode with eight
moments of it, colour above depth, to look at by eye. --all opens every picture of every episode (for when this
is the only copy), not only eight.

Needs numpy and OpenCV only. Reads, never changes an episode.
"""
from __future__ import annotations

import argparse
import collections
import sys
from pathlib import Path

import cv2
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episodes as E
import policyio as pio


def moving(p, rate, still_deg=0.5):
    """As train.py: the pose changes within the next half second, or it is the last half second."""
    n, w = len(p), max(1, int(round(0.5 * rate)))
    keep = np.zeros(n, bool)
    for i in range(n):
        keep[i] = i >= n - w or np.abs(p[i + 1:i + 1 + w] - p[i]).max() > still_deg
    return keep


def check(d, sheet=None, every=False):
    ep = E.load(d)
    m, t, q, cmd = ep["meta"], ep["t"], ep["q"], ep["cmd"]
    n, bad = len(t), []
    out = {"name": d.name, "task": m["task"], "success": m["success"], "steps": n}
    if n < 2:
        return out, ["fewer than two steps"]
    dt = np.diff(t)
    rate = 1.0 / max(1e-6, float(np.median(dt)))
    names = np.array(m["drivers"])[ep["driver"]]
    has_cmd = np.isfinite(cmd).all(axis=1)
    p = q.copy()
    p[has_cmd] = cmd[has_cmd]
    keep = moving(np.concatenate([p, q], axis=1), m["rate_hz"])
    out.update(seconds=round(float(t[-1] - t[0]), 1), rate=round(rate, 1), said_rate=m["rate_hz"],
               gaps=int((dt > 3.0 / rate).sum()), longest_gap_s=round(float(dt.max()), 1),
               drivers=dict(collections.Counter(names.tolist())),
               kept=int((keep & (names != "local")).sum()), with_cmd=int(has_cmd.sum()),
               moved_deg=np.round(q.max(0) - q.min(0), 1).tolist(),
               camera=[m["camera"].get("width"), m["camera"].get("height")])
    if abs(rate - m["rate_hz"]) > 0.1 * m["rate_hz"]:
        bad.append(f"recorded at {rate:.1f} a second, meta says {m['rate_hz']}")
    if (dt <= 0).any():
        bad.append("step times go backwards")
    if not np.isfinite(q).all():
        bad.append("measured angles hold NaN")
    if has_cmd.sum() < 0.5 * n:
        bad.append(f"only {int(has_cmd.sum())} of {n} steps carry a command")
    else:
        lag = np.abs(cmd[has_cmd] - q[has_cmd])
        out["cmd_minus_measured_deg"] = {"arm_typical": round(float(np.median(lag[:, pio.ARM].max(1))), 2),
                                         "arm_worst": round(float(lag[:, pio.ARM].max()), 1),
                                         "gripper_worst": round(float(lag[:, pio.GRIPPER].max()), 1)}
        jump = np.abs(np.diff(cmd[has_cmd][:, pio.ARM], axis=0)).max() if has_cmd.sum() > 1 else 0.0
        out["biggest_arm_command_step_deg"] = round(float(jump), 2)
        if jump > 5.0:
            bad.append(f"the arm command jumps {jump:.1f} deg between two steps: is it the move's end point, not the way-point?")
    rgb = len(list((d / "rgb").glob("*.jpg")))
    dep = len(list((d / "depth").glob("*.png"))) if (d / "depth").is_dir() else 0
    if rgb != n:
        bad.append(f"{rgb} colour pictures for {n} steps")
    if dep not in (0, n):
        bad.append(f"{dep} depth pictures for {n} steps")
    if every:
        broken = 0
        for i in range(n):
            img = cv2.imread(str(d / "rgb" / f"{i:06d}.jpg"), cv2.IMREAD_COLOR)
            dz = cv2.imread(str(d / "depth" / f"{i:06d}.png"), cv2.IMREAD_UNCHANGED) if dep else None
            want = (m["camera"].get("height"), m["camera"].get("width"))
            broken += img is None or img.shape[:2] != want or (dep and (dz is None or dz.shape != want or dz.dtype != np.uint16))
        out["pictures_opened"] = n
        if broken:
            bad.append(f"{broken} of {n} steps have a picture that cannot be opened or has the wrong size")
    picks = np.unique(np.linspace(0, n - 1, 8).round().astype(int))
    tiles, valid, same = [], [], 0
    last = None
    for i in picks:
        try:
            img = E.read_rgb(d, int(i))
        except FileNotFoundError:
            bad.append(f"colour picture {i} cannot be read")
            continue
        if img.shape[1] != m["camera"].get("width") or img.shape[0] != m["camera"].get("height"):
            bad.append(f"picture {i} is {img.shape[1]}x{img.shape[0]}, meta says {m['camera']}")
        if last is not None and last.shape == img.shape and np.abs(img.astype(int) - last).mean() < 0.01:
            same += 1
        last = img
        dz = E.read_depth(d, int(i)) if dep else None
        small = cv2.resize(img, (424, 240), interpolation=cv2.INTER_AREA)
        if dz is not None:
            metres = dz.astype(np.float32) * m["depth_scale"]
            ok = (metres > 0.03) & (metres < pio.DEPTH_MAX_M)
            valid.append(float(ok.mean()))
            g = np.where(ok, 255 - np.clip(metres / pio.DEPTH_MAX_M, 0, 1) * 255, 0).astype(np.uint8)
            small = np.vstack([small, cv2.resize(cv2.applyColorMap(g, cv2.COLORMAP_TURBO), (424, 240), interpolation=cv2.INTER_NEAREST)])
        cv2.putText(small, f"{i}  t={t[i] - t[0]:.1f}s  {names[i]}", (6, 18), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
        tiles.append(small)
    if same:
        bad.append(f"{same} of {len(picks) - 1} sampled pictures are the same as the one before: is the camera feed live?")
    if valid:
        out["depth_valid_share"] = round(float(np.mean(valid)), 2)
        if np.mean(valid) < 0.2:
            bad.append(f"only {np.mean(valid):.0%} of the depth picture is between 3 cm and {pio.DEPTH_MAX_M} m")
    if sheet and tiles:
        Path(sheet).mkdir(parents=True, exist_ok=True)
        cols = 4
        while len(tiles) % cols:
            tiles.append(np.zeros_like(tiles[0]))
        rows = [np.hstack(tiles[r:r + cols]) for r in range(0, len(tiles), cols)]
        cv2.imwrite(str(Path(sheet) / f"{d.name}.jpg"), np.vstack(rows), [cv2.IMWRITE_JPEG_QUALITY, 85])
    return out, bad


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("episodes")
    ap.add_argument("--sheet", default=None)
    ap.add_argument("--only", default=None)
    ap.add_argument("--all", action="store_true")
    a = ap.parse_args()
    dirs = [d for d in E.list_episodes(a.episodes) if a.only in (None, d.name)]
    if not dirs:
        sys.exit(f"no episodes in {a.episodes}")
    per_task = collections.defaultdict(lambda: [0, 0, 0, 0.0])
    problems = 0
    for d in dirs:
        out, bad = check(d, a.sheet, a.all)
        print(out)
        for b in bad:
            print("   PROBLEM:", b)
        problems += len(bad)
        c = per_task[out["task"]]
        c[0] += 1
        c[1] += out["success"] is True
        c[2] += out.get("kept", 0)
        c[3] += out.get("seconds", 0.0)
    print()
    for task, (n, good, kept, secs) in per_task.items():
        print(f"task {task!r}: {n} episodes, {good} marked done, {kept} steps training would keep, {secs / 60:.1f} min recorded")
    print(f"{problems} problem(s)")


if __name__ == "__main__":
    main()
