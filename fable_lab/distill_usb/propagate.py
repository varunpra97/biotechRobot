"""One teacher answer on one picture -> labels on every picture of that desk.

The teacher's five points on the first picture seed box fits (refine.py); the fitted poses are re-measured in every
other view of the same desk and averaged; the opening comes from the rim in the close views. The named points the
small model is taught are then projected into every picture. Only camera poses and stated sizes are used.

    python propagate.py <folder name or glob under data/distill_usb/episodes> ...

Writes labels_all.json in each folder: {"labels": {"<k>_<cam>": {name: [u, v] or null}}, "features": {...}, "report": {...}}.
"""
from __future__ import annotations

import json
import sys

import cv2
import numpy as np

import recipe
import refine
import simctl

MM = 0.001
NAMES = ["plug_grip", "plug_tip", "plug_cable", "block_top", "block_front_edge", "opening"]


def finger_mask(gray):
    """The robot's own fingers in a wrist picture: the black shapes that reach the bottom edge."""
    d = (gray < 48).astype(np.uint8)
    n, lab, st, _ = cv2.connectedComponentsWithStats(d)
    m = np.zeros_like(d)
    for i in range(1, n):
        x, y, w, h, a = st[i]
        if y + h >= gray.shape[0] - 1 and a > 2000:
            m[lab == i] = 1
    return cv2.dilate(m, np.ones((15, 15), np.uint8))


def measure(D):
    """Poses of the block and the plug's grip, the opening, and which way the plug points, for a toured desk with a teacher answer on picture 0."""
    R = recipe.Run(D)
    ep, desk = R.ep, R.desk
    seed = {n: (tuple(p) if p else None) for n, p in json.loads((D / "teacher_answers.json").read_text())["points"]["0_W"].items()}
    rep = {}
    blk0, why = R.fit_block("boot", 0, seed)
    if blk0 is None:
        return None, {"error": "block at the teacher's point: " + why}
    grip0, why = R.fit_grip("boot", 0, seed)
    if grip0 is None:
        return None, {"error": "plug at the teacher's points: " + why}
    c0 = ep.cam(0)
    cand = []
    for sgn in (1, -1):
        n = sgn * np.array([np.cos(blk0["yaw"]), np.sin(blk0["yaw"]), 0.0])
        cand.append((float(np.linalg.norm(c0.project(np.array([blk0["x"], blk0["y"], desk + 15 * MM]) + n * 15 * MM)[0] - np.array(seed["opening"]))), n))
    cand.sort(key=lambda t: t[0])
    if cand[0][0] > 25 or cand[0][0] > 0.5 * cand[1][0]:
        return None, {"error": "the teacher's opening point does not pick a face"}
    n = cand[0][1]
    tip = np.array(grip0["tip_dir"])
    views = [v for v in json.loads((D / "views.json").read_text())["views"] if v["ok"]]
    B, G = [], []
    for v in views[1:]:
        k = v["k"]
        c, g = ep.cam(k), R.gray(k)
        sb = c.project([blk0["x"], blk0["y"], desk + 30 * MM])[0]
        if 20 < sb[0] < c.w - 20 and 20 < sb[1] < c.h - 20:
            f, _ = R.fit_block("boot", k, {"block_top": tuple(sb)})
            if f is not None:
                yaw = f["yaw"] if np.array([np.cos(f["yaw"]), np.sin(f["yaw"])]) @ n[:2] > 0 else f["yaw"] + np.pi
                B.append([f["x"], f["y"], np.cos(yaw), np.sin(yaw)])
        sp = c.project([grip0["x"], grip0["y"], desk + 8 * MM])[0]
        if 20 < sp[0] < c.w - 20 and 20 < sp[1] < c.h - 20 and g[int(sp[1]), int(sp[0])] < 95:
            f, _ = R.fit_grip("boot", k, {"plug_grip": tuple(sp)}, tip_hint=tip)
            if f is not None:
                G.append([f["x"], f["y"], f["tip_dir"][0], f["tip_dir"][1]])
    if len(B) < 3 or len(G) < 2:
        return None, {"error": f"too few good views (block {len(B)}, plug {len(G)})"}
    B, G = np.array(B), np.array(G)
    rep["block_views"], rep["plug_views"] = len(B), len(G)
    rep["block_spread_mm"] = [round(float(np.ptp(B[:, 0]) / MM), 2), round(float(np.ptp(B[:, 1]) / MM), 2)]
    rep["plug_spread_mm"] = [round(float(np.ptp(G[:, 0]) / MM), 2), round(float(np.ptp(G[:, 1]) / MM), 2)]
    byaw = float(np.arctan2(B[:, 3].mean(), B[:, 2].mean()))
    n = np.array([np.cos(byaw), np.sin(byaw), 0.0])
    e = np.cross([0, 0, 1.0], n)
    bc = np.array([np.median(B[:, 0]), np.median(B[:, 1])])
    gc = np.array([np.median(G[:, 0]), np.median(G[:, 1])])
    tip = np.array([G[:, 2].mean(), G[:, 3].mean()])
    tip /= np.linalg.norm(tip)
    fp = np.array([bc[0], bc[1], 0.0]) + n * 15 * MM
    lips = []
    for v in views:
        c, g = ep.cam(v["k"]), R.gray(v["k"])
        rs = [refine.lips_centre(g, c, fp, n, desk + dz * MM) for dz in (14.0, 14.5, 15.0, 15.5)]
        rs = [r for r in rs if r is not None]
        if len(rs) >= 3:
            lips.append((float((c.p - fp) @ e) / float((c.p - fp) @ n), float(np.mean([r["centre_mm"] for r in rs]))))
    off = 0.0
    if len(lips) >= 3:
        Lp = np.array(lips)
        coef, *_ = np.linalg.lstsq(np.stack([np.ones(len(Lp)), Lp[:, 0]], axis=1), Lp[:, 1], rcond=None)
        off = float(coef[0])
    rep["rim_views"], rep["opening_off_block_middle_mm"] = len(lips), round(off, 3)
    F = {
        "plug_grip": [gc[0], gc[1], desk + 8 * MM],
        "plug_tip": [*(gc + tip * 24.25 * MM), desk + 6.25 * MM],
        "plug_cable": [*(gc - tip * 20.5 * MM), desk + 5 * MM],
        "block_top": [bc[0], bc[1], desk + 30 * MM],
        "block_front_edge": [*(bc + n[:2] * 15 * MM), desk + 30 * MM],
        "opening": [*(fp[:2] + e[:2] * off * MM), desk + 15 * MM],
    }
    return {"features": {k: [float(x) for x in v] for k, v in F.items()}, "normal": n[:2].tolist(), "tip_dir": tip.tolist()}, rep


def labels(D, M, ks=None):
    R = recipe.Run(D)
    ep = R.ep
    n = np.array([*M["normal"], 0.0])
    F = {k: np.array(v) for k, v in M["features"].items()}
    out = {}
    views = [v for v in json.loads((D / "views.json").read_text())["views"] if v["ok"]] if ks is None else [{"k": k} for k in ks]
    for v in views:
        for cam in (("W", "T") if v["k"] == 0 else ("W",)):
            if not ep.img_path(v["k"], cam).exists():
                continue
            c, g = ep.cam(v["k"], cam), R.gray(v["k"], cam)
            fm = finger_mask(g) if cam == "W" else np.zeros_like(g)
            lab = {}
            for name, X in F.items():
                px, depth = c.project(X)
                ok = depth > 0 and 6 <= px[0] < c.w - 6 and 6 <= px[1] < c.h - 6
                if ok and fm[int(px[1]), int(px[0])]:
                    ok = False
                if ok and name == "opening" and (c.p - X) @ n < 0.02:
                    ok = False
                if ok and name == "block_front_edge" and (c.p - X) @ n < -0.05 and cam == "W":
                    ok = True                                            # the top edge is seen from above whichever side the camera is on
                lab[name] = [round(float(px[0]), 1), round(float(px[1]), 1)] if ok else None
            out[f"{v['k']}_{cam}"] = lab
    return out


def harvest(D):
    """Labels for the pictures a recipe episode took while the plug still lay on the desk, from the recipe's own verified
    measurements (socket and plug phases done, i.e. every check passed). No truth and no teacher needed."""
    S = json.loads((D / "recipe_state.json").read_text())
    if "socket" not in S or "plug" not in S:
        return None
    desk = simctl.Episode(D).desk
    n = np.array(S["socket"]["normal"])
    bc, gc, tip = np.array(S["socket"]["block_xy"]), np.array(S["plug"]["grip"]), np.array(S["plug"]["tip_dir"])
    F = {"plug_grip": [gc[0], gc[1], desk + 8 * MM], "plug_tip": [*(gc + tip * 24.25 * MM), desk + 6.25 * MM], "plug_cable": [*(gc - tip * 20.5 * MM), desk + 5 * MM],
         "block_top": [bc[0], bc[1], desk + 30 * MM], "block_front_edge": [*(bc + n * 15 * MM), desk + 30 * MM], "opening": S["socket"]["opening"]}
    M = {"features": {k: [float(x) for x in v] for k, v in F.items()}, "normal": n.tolist(), "tip_dir": tip.tolist()}
    L = labels(D, M, ks=range(0, S["plug"]["last_k_on_desk"] + 1))
    (D / "labels_all.json").write_text(json.dumps({"labels": L, **M, "report": {"from": "recipe measurements (harvest)"}}, indent=1))
    return len(L)


def main():
    if sys.argv[1] == "--harvest":
        for pat in sys.argv[2:]:
            for D in sorted(simctl.EPISODES.glob(pat)):
                if (D / "recipe_state.json").exists():
                    print(D.name, "harvested pictures:", harvest(D))
        return
    for pat in sys.argv[1:]:
        for D in sorted(simctl.EPISODES.glob(pat)):
            if not (D / "teacher_answers.json").exists() or not (D / "views.json").exists():
                continue
            M, rep = measure(D)
            if M is None:
                print(D.name, "NOT USABLE:", rep["error"])
                continue
            L = labels(D, M)
            (D / "labels_all.json").write_text(json.dumps({"labels": L, **M, "report": rep}, indent=1))
            print(D.name, len(L), "pictures labelled;", rep)


if __name__ == "__main__":
    main()
