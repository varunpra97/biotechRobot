"""Turn what a driver identified in a few pictures into labels on every picture of the episode, using the wrist depth.

A driver (Fable, or later a teacher answering one question) writes points.jsonl: {"k": picture, "name": words, "uv": [u, v]}.
The depth picture gives that pixel a 3-D place. A thing that does not move keeps that place for the whole episode; a
thing the gripper can carry keeps it while the jaws are open, and keeps its place IN THE GRIPPER while it is held. So
each identification is projected into the other pictures where the thing is still where it was, and the depth picture
there says whether it is in view (reading agrees), hidden (something nearer is in the way) or unknown (no reading).

Only the camera's pose, the depth pictures and the gripper's own state are used: no ground truth.

    python labels.py usb|tube <episode name or glob> ...

Writes labels_all.json in each folder: {"labels": {"<k>": {name: [u, v] or null}}, "report": {...}}. A name is left
out of a picture's labels when it is unknown there (the trainer then does not ask about it in that picture).
"""
from __future__ import annotations

import json
import sys

import numpy as np

import ctl
import geom
import rotor
import vlmio

TOL_M, TOL_REL = 0.004, 0.015          # a reading within 4 mm + 1.5 % of the expected distance counts as "that surface"
EDGE = 8                               # pixels from the picture's edge inside which a point is not labelled


def canon(task, name):
    """The feature a driver's words mean, or None."""
    T = vlmio.tasks()[task]
    key = name.strip().lower().replace(" ", "_")
    if key in T["features"]:
        return key
    return T.get("aliases", {}).get(name.strip().lower())


def read_depth(depth, u, v, r, how):
    """Distance along the camera's axis of the thing at a pixel: the NEARER readings within r pixels. A point on a thing's
    edge (a plug's tip) has the background in half its window, and a hole's middle shows its bottom; in both cases the
    nearer surface is the one meant. None if too few readings."""
    h, w = depth.shape
    ui, vi = int(round(u)), int(round(v))
    win = depth[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1]
    good = win[win > 0]
    if len(good) < 0.3 * win.size:
        return None
    return float(np.percentile(good, 20 if how == "rim" else 25))


def held(state):
    g = state["gripper"]
    return g["commanded_mm"] < 30.0 and g["finger_push_N"][0] > 4.0


def build(task, D):
    T = vlmio.tasks()[task]
    ep = ctl.Episode(D)
    ks = sorted(int(p.name[4:8]) for p in D.glob("obs_*_W.png") if (D / f"out_{p.name[4:8]}.json").exists())
    st = {k: ep.reply(k)["state"] for k in ks}
    cams = {k: ctl.Cam(st[k]["cameras"]["W"]) for k in ks}
    hold = {k: held(st[k]) for k in ks}
    tool = {}
    for k in ks:
        Tm = np.eye(4)
        Tm[:3, :3], Tm[:3, 3] = np.array(st[k]["arm"]["tool_axes_columns"]), np.array(st[k]["arm"]["tool_point"])
        tool[k] = Tm
    # runs of pictures over which the gripper's holding state does not change
    seg, s = {}, 0
    for i, k in enumerate(ks):
        if i and hold[k] != hold[ks[i - 1]]:
            s += 1
        seg[k] = s
    depth = {}

    def dep(k):
        if k not in depth:
            depth[k] = ep.depth(k)
        return depth[k]

    labels = {str(k): {} for k in ks}
    rep = {"identified": 0, "placed_in_3d": 0, "unknown_names": [], "agreement_px": []}
    idents, said_absent = [], []
    pf = D / "points.jsonl"
    for line in (pf.read_text(encoding="utf-8").splitlines() if pf.exists() else []):
        if not line.strip():
            continue
        r = json.loads(line)
        n = canon(task, r["name"])
        if n is None:
            if r["name"] not in rep["unknown_names"]:
                rep["unknown_names"].append(r["name"])
            continue
        if int(r["k"]) in cams and r["uv"] is None:
            said_absent.append((int(r["k"]), n))                 # the teacher says it is not in this picture
        elif int(r["k"]) in cams:
            idents.append((int(r["k"]), n, (float(r["uv"][0]), float(r["uv"][1]))))
    rep["identified"] = len(idents)
    spread = {}                                     # (picture, name) -> [(pixel, distance in pictures from its source)]
    for k0, n, uv in idents:
        F = T["features"][n]
        if F.get("ring") or (F.get("not_when_held") and hold[k0]):
            continue                                 # (a ring feature is labelled by spread_ring; a held tube's cap is not "in the stand")
        how = "rim" if F.get("hole") else "median"
        z = read_depth(dep(k0), uv[0], uv[1], 6 if how == "rim" else 4, how)
        if z is None:
            continue
        rep["placed_in_3d"] += 1
        X = cams[k0].at_depth(uv[0], uv[1], z)
        moves = bool(F.get("moves"))
        X_tool = np.linalg.inv(tool[k0]) @ np.array([*X, 1.0])
        for k in ks:
            if k == k0:
                continue
            if moves and seg[k] != seg[k0]:
                continue                             # the thing may have been picked up or put down in between
            if F.get("not_when_held") and hold[k]:
                continue
            Xk = (tool[k] @ X_tool)[:3] if (moves and hold[k0]) else X
            px, zc = cams[k].project(Xk)
            if zc <= 0.02 or not (EDGE <= px[0] < cams[k].w - EDGE and EDGE <= px[1] < cams[k].h - EDGE):
                state = None                         # outside this picture
            else:
                zr = read_depth(dep(k), px[0], px[1], 6 if how == "rim" else 4, how)
                if zr is None:
                    continue                         # no reading there: unknown, say nothing
                tol = TOL_M + TOL_REL * zc
                if zr < zc - tol:
                    state = None                     # something nearer is in the way
                elif zr > zc + tol:
                    continue                         # the surface is not there any more: do not guess
                else:
                    state = [round(float(px[0]), 1), round(float(px[1]), 1)]
            spread.setdefault((k, n), []).append((state, abs(k - k0)))
    for (k, n), lst in spread.items():
        lst.sort(key=lambda t: t[1])
        seen = [s_ for s_, _ in lst if s_ is not None]
        labels[str(k)][n] = seen[0] if seen else None
    ring_done = {k for k, v in labels.items() for n in v if T["features"][n].get("ring")}
    for k0, n, uv in idents:                         # the driver's own pixels come first, and check the spreading
        if (k0, n) in spread:
            for s_, _ in spread[(k0, n)]:
                if s_ is not None:
                    rep["agreement_px"].append(round(float(np.hypot(s_[0] - uv[0], s_[1] - uv[1])), 1))
        if T["features"][n].get("ring") and str(k0) in ring_done:
            continue                                 # in a tour the ring rule decides which bore is "nearest the middle", not the teacher's choice of bore
        labels[str(k0)][n] = [round(uv[0], 1), round(uv[1], 1)]
    if (D / "views.json").exists():                  # a tour: nothing was touched, so the rotor's places can be worked out for every picture
        rep["ring"] = spread_ring(task, T, idents, ks, cams, dep, labels)
    for k0, n in said_absent:
        labels[str(k0)].setdefault(n, None)
    labels = {k: v for k, v in labels.items() if v}
    rep["pictures_labelled"] = len(labels)
    rep["labels_in_view"] = sum(1 for v in labels.values() for p in v.values() if p is not None)
    rep["labels_not_in_view"] = sum(1 for v in labels.values() for p in v.values() if p is None)
    if rep["agreement_px"]:
        rep["agreement_median_px"] = float(np.median(rep["agreement_px"]))
    (D / "labels_all.json").write_text(json.dumps({"labels": labels, "report": rep}, indent=1))
    return rep


def spread_ring(task, T, idents, ks, cams, dep, labels):
    """Labels for "the empty rotor bore nearest the middle of the picture" in every picture of a tour, from ONE picture in
    which the teacher marked the hub's middle and one empty bore: that gives the rotor's axis and how it is turned, the depth
    pictures say which of the 24 places hold a tube, and each picture's answer follows."""
    ring = [n for n, F in T["features"].items() if F.get("ring")]
    if not ring or "rotor_centre" not in T["features"]:
        return None
    name = ring[0]
    by_k = {}
    for k0, n, uv in idents:
        by_k.setdefault(k0, {})[n] = uv
    ref = next((k for k, d in by_k.items() if "rotor_centre" in d and name in d), None)
    if ref is None:
        return None
    H = rotor.hub(cams[ref], dep(ref), by_k[ref]["rotor_centre"])
    M = geom.point_at(cams[ref], dep(ref), *by_k[ref][name], r=6, rim=True)
    if H is None or M is None:
        return {"error": "could not place the hub or the marked bore in 3-D"}
    A, z_hub, _ = H
    phase = rotor.phase_from(A, M)
    r_marked = float(np.linalg.norm(M[:2] - A))
    occ = {}
    for n in range(rotor.N):                          # a place's state: the first picture whose depth can tell, nearest views first
        th = phase + n * rotor.STEP
        votes = [rotor.occupied(cams[k], dep(k), A, z_hub, th) for k in ks]
        votes = [v for v in votes if v is not None]
        occ[n] = None if not votes else (sum(votes) > len(votes) / 2)
    out = {"ref_picture": ref, "axis": [float(A[0]), float(A[1])], "hub_top_z": z_hub, "phase_deg": float(np.degrees(phase)), "marked_bore_radius_mm": r_marked * 1000,
           "occupied_places": [n for n, v in occ.items() if v], "unknown_places": [n for n, v in occ.items() if v is None], "labelled": 0, "not_in_view": 0}
    for k in ks:
        c = cams[k]
        best, unsure = None, False
        for n in range(rotor.N):
            if occ[n] is not False:
                continue
            th = phase + n * rotor.STEP
            vis = rotor.mouth_in_view(c, dep(k), A, z_hub, th)
            if vis is None:
                unsure = True
            elif vis:
                px = c.project(rotor.mouth(A, z_hub, th))[0]
                d = float(np.hypot(px[0] - (c.w / 2 - 0.5), px[1] - (c.h / 2 - 0.5)))
                if best is None or d < best[0]:
                    best = (d, px)
        if best is not None and not unsure:
            labels[str(k)][name] = [round(float(best[1][0]), 1), round(float(best[1][1]), 1)]
            out["labelled"] += 1
        elif best is None and not unsure:
            labels[str(k)][name] = None
            out["not_in_view"] += 1
    return out


if __name__ == "__main__":
    task = sys.argv[1]
    for pat in sys.argv[2:]:
        for D in sorted(ctl.episodes(task).glob(pat)):
            if (D / "task.json").exists():
                r = build(task, D)
                print(D.name, {k: v for k, v in r.items() if k != "agreement_px"})
