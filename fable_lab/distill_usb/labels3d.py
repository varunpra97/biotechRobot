"""From a teacher's pixel labels in a few pictures to 3-D points, and from those to labels in EVERY picture.

The teacher (Fable) marks corners in two pictures of the plug, two of the block's top and two of the opening.
Each mark is turned into a point of the robot frame with the camera pose of that picture and one known height
(task.json's dimensions): no ground truth. Because the plug (until it is picked up) and the socket do not move,
that point can then be projected into every other picture of the same desk: one teacher label becomes ~30.

    python labels3d.py check <episode dir>          the checks a labeller runs on its own labels.json
    python labels3d.py features <episode dir>       print the 3-D features (after labelling)
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

from simctl import Cam

MM = 0.001


def _cam(D, k, cam="W"):
    return Cam(json.loads((Path(D) / f"out_{int(k):04d}.json").read_text())["state"]["cameras"][cam])


def _dims(D):
    t = json.loads((Path(D) / "task.json").read_text())["known_dimensions_mm"]
    return t, t["desk_top_height"] * MM


def plug_from_view(D, k, lab):
    """Grip-top rectangle and shell tip from one picture's marks. Returns dict of 3-D points."""
    dims, desk = _dims(D)
    c = _cam(D, k)
    zg = desk + dims["plug_moulded_grip"]["thickness"] * MM
    zs = desk + (dims["plug_moulded_grip"]["thickness"] / 2 + dims["plug_metal_shell"]["thickness"] / 2) * MM
    gt = [c.on_plane_z(*p, zg) for p in lab["grip_tip"]]
    gc = [c.on_plane_z(*p, zg) for p in lab["grip_cable"]]
    st = [c.on_plane_z(*p, zs) for p in lab["shell_tip"]]
    return {"grip_tip": gt, "grip_cable": gc, "shell_tip": st}


def block_from_view(D, k, lab):
    dims, desk = _dims(D)
    c = _cam(D, k)
    zt = desk + dims["socket_block"]["height"] * MM
    return {"top_front": [c.on_plane_z(*p, zt) for p in lab["top_front"]], "top_back": [c.on_plane_z(*p, zt) for p in lab["top_back"]]}


def face_plane(block3d):
    """The block's front face: a point on it and its outward normal (horizontal), from the top front edge and the back edge."""
    a, b = (np.asarray(p) for p in block3d["top_front"])
    mid_back = (np.asarray(block3d["top_back"][0]) + np.asarray(block3d["top_back"][1])) / 2
    e = (b - a) / np.linalg.norm(b - a)
    n = np.array([e[1], -e[0], 0.0])
    if n @ ((a + b) / 2 - mid_back) < 0:
        n = -n
    return (a + b) / 2, n


def open_from_view(D, k, lab, plane):
    c = _cam(D, k)
    return {key: c.on_plane(*lab[key], *plane) for key in ("lip_left", "lip_right", "lip_top", "lip_bottom")}


def _mean_views(per_view, key):
    """Average a list-valued key over views, matching points by nearness to the first view's."""
    ref = [np.asarray(p) for p in per_view[0][key]]
    out = []
    for r in ref:
        pts = [min((np.asarray(p) for p in v[key]), key=lambda p: np.linalg.norm(p - r)) for v in per_view]
        out.append(np.mean(pts, axis=0))
    return out


def features(D, labels=None):
    """All 3-D features of one desk from its labels.json: corners, and the named points the small model is taught."""
    D = Path(D)
    L = labels or json.loads((D / "labels.json").read_text())
    dims, desk = _dims(D)
    pv = [plug_from_view(D, k, lab) for k, lab in L["plug"].items()]
    bv = [block_from_view(D, k, lab) for k, lab in L["block"].items()]
    F, rep = {}, {}
    gt, gc, st = _mean_views(pv, "grip_tip"), _mean_views(pv, "grip_cable"), _mean_views(pv, "shell_tip")
    tf, tb = _mean_views(bv, "top_front"), _mean_views(bv, "top_back")
    block = {"top_front": tf, "top_back": tb}
    plane = face_plane(block)
    ov = [open_from_view(D, k, lab, plane) for k, lab in L["open"].items()]
    lips = {key: np.mean([v[key] for v in ov], axis=0) for key in ("lip_left", "lip_right", "lip_top", "lip_bottom")}
    c_side = (lips["lip_left"] + lips["lip_right"]) / 2
    c_h = (lips["lip_top"][2] + lips["lip_bottom"][2]) / 2
    opening = np.array([c_side[0], c_side[1], c_h])
    F["corners"] = {"grip_tip": gt, "grip_cable": gc, "shell_tip": st, "top_front": tf, "top_back": tb, **{k: [v] for k, v in lips.items()}}
    F["points"] = {
        "plug_grip": np.mean(gt + gc, axis=0),              # middle of the moulded grip's top face
        "plug_tip": np.mean(st, axis=0),                    # middle of the metal shell's free end (top edge)
        "plug_cable": np.mean(gc, axis=0),                  # where the cable leaves the grip (middle of the grip's cable end, top edge)
        "block_top": np.mean(tf + tb, axis=0),              # middle of the block's top face
        "block_front_edge": np.mean(tf, axis=0),            # middle of the top edge above the opening
        "opening": opening,                                 # middle of the socket's opening, on the block's face
    }
    F["face"] = {"point": plane[0], "normal": plane[1]}
    # ---- the checks: stated dimensions and agreement between the two pictures (mm) ----
    d = lambda a, b: float(np.linalg.norm(np.asarray(a) - np.asarray(b)) / MM)
    rep["grip_width_mm (16.0)"] = [round(d(*gt), 2), round(d(*gc), 2)]
    rep["grip_length_mm (25.0)"] = [round(min(d(gt[0], q) for q in gc), 2), round(min(d(gt[1], q) for q in gc), 2)]
    rep["shell_width_mm (12.0)"] = round(d(*st), 2)
    rep["shell_tip_beyond_grip_mm (11.75)"] = round(d(np.mean(st, axis=0), np.mean(gt, axis=0)), 2)
    rep["block_top_front_edge_mm (40.0)"] = round(d(*tf), 2)
    rep["block_top_back_edge_mm (40.0)"] = round(d(*tb), 2)
    rep["block_top_depth_mm (30.0)"] = [round(min(d(tf[0], q) for q in tb), 2), round(min(d(tf[1], q) for q in tb), 2)]
    rep["lips_outer_width_mm (about 14.9)"] = round(d(lips["lip_left"], lips["lip_right"]), 2)
    rep["lips_outer_height_mm (about 7.5)"] = round(d(lips["lip_top"], lips["lip_bottom"]), 2)
    rep["opening_centre_above_desk_mm (15.0)"] = round((opening[2] - desk) / MM, 2)
    rep["opening_centre_from_block_middle_mm (under 1)"] = round(float((c_side - np.mean(tf, axis=0)) @ ((tf[1] - tf[0]) / np.linalg.norm(tf[1] - tf[0]))) / MM, 2)
    if len(pv) > 1:
        rep["two_pictures_disagree_mm: plug corners"] = [round(max(np.linalg.norm(min((np.asarray(p) for p in pv[1][key]), key=lambda p: np.linalg.norm(p - np.asarray(r))) - np.asarray(r)) for r in pv[0][key]) / MM, 2) for key in ("grip_tip", "grip_cable", "shell_tip")]
    if len(bv) > 1:
        rep["two_pictures_disagree_mm: block corners"] = [round(max(np.linalg.norm(min((np.asarray(p) for p in bv[1][key]), key=lambda p: np.linalg.norm(p - np.asarray(r))) - np.asarray(r)) for r in bv[0][key]) / MM, 2) for key in ("top_front", "top_back")]
    if len(ov) > 1:
        rep["two_pictures_disagree_mm: opening centre sideways"] = round(float(np.linalg.norm(((ov[0]["lip_left"] + ov[0]["lip_right"]) - (ov[1]["lip_left"] + ov[1]["lip_right"]))[:2]) / 2 / MM), 2)
    F["report"] = rep
    return F


def to_json(F):
    conv = lambda v: [conv(x) for x in v] if isinstance(v, list) else (np.round(np.asarray(v, float), 5).tolist() if isinstance(v, np.ndarray) else v)
    return {"corners": {k: conv(v) for k, v in F["corners"].items()}, "points": {k: conv(v) for k, v in F["points"].items()},
            "face": {k: conv(v) for k, v in F["face"].items()}, "report": F["report"]}


if __name__ == "__main__":
    op, D = sys.argv[1], Path(sys.argv[2])
    F = features(D)
    if op == "check":
        print("Checks on labels.json (expected values in brackets). Nothing here uses the true positions:")
        for k, v in F["report"].items():
            print(f"  {k}: {v}")
    else:
        print(json.dumps(to_json(F), indent=1))
