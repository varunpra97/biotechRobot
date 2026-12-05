"""Shapes of the things in the two-arm cell-culture scene, made here from their dimensions (no CAD files): a T25
flask and its screw cap, a round media bottle, a 10 mL serological pipette, its paper wrapper (sleeve and tear-off
end), a pistol-grip pipette controller. Run once to write the OBJ files into twoarm/assets:

    ../.venv-isaac/Scripts/python.exe fable_lab/twoarm/parts.py

Every part has a visual mesh and a collision mesh made of separate CONVEX pieces (the simulator wraps each piece in
its own convex hull). Dimensions are typical catalogue figures, not one maker's drawing.                [estimated]
All lengths in metres. Each part's own frame is given with its dimensions below.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import trimesh

A = Path(__file__).resolve().parent / "assets"
MM = 0.001

# ---- T25 flask, lying on its large face. Frame: origin at the middle of the tail end's bottom edge; +x along the flask
# toward the neck, +y across it, +z up from the face it lies on.
FLASK = {"body_len": 62 * MM, "width": 50 * MM, "height": 24 * MM, "shoulder_len": 18 * MM, "shoulder_width": 26 * MM,
         "wall": 1.2 * MM, "neck_od": 20 * MM, "neck_id": 16.5 * MM, "neck_len": 20 * MM, "neck_up_deg": 15.0,
         "neck_base": (78 * MM, 0.0, 13 * MM),          # where the neck's axis leaves the shoulder
         "mass": 0.012, "medium_ml": 5.0}
CAP = {"od": 24 * MM, "len": 15 * MM, "on_neck": 12 * MM, "mass": 0.0025}        # frame: origin at the open end's middle, +z out through the closed end
# ---- media bottle, round. Frame: origin at the middle of the bottom, +z up.
BOTTLE = {"body_r": 28 * MM, "body_h": 82 * MM, "shoulder_h": 12 * MM, "neck_or": 17 * MM, "neck_ir": 14.5 * MM, "neck_h": 16 * MM,
          "wall": 1.5 * MM, "mass": 0.035, "medium_ml": 60.0}
# ---- 10 mL serological pipette. Frame: origin at the tip's end, +z up the axis to the mouthpiece end.
PIPETTE = {"len": 320 * MM, "tip_len": 42 * MM, "tip_od": 3.0 * MM, "body_od": 9.6 * MM, "body_id": 8.0 * MM, "mouth_len": 28 * MM, "mouth_od": 8.0 * MM,
           "mass": 0.009, "capacity_ml": 11.0}
# ---- its wrapper. The sleeve covers the pipette from below the tip to SLEEVE_TOP; the end piece covers the rest and tears off.
WRAP = {"od": 14 * MM, "below_tip": 8 * MM, "sleeve_top": 272 * MM, "end_top": 332 * MM, "mass_sleeve": 0.0012, "mass_end": 0.0003}
# ---- pipette controller (pistol grip). Frame: origin at the middle of the nosepiece's opening, +z out of the nose (the
# way the pipette points), +x toward the back (the hand's side); see controller().
CTRL = {"nose_r": 13 * MM, "nose_len": 38 * MM, "socket_depth": 16 * MM, "head_len": 95 * MM, "head_w": 34 * MM, "head_h": 40 * MM,
        "handle_len": 105 * MM, "handle_w": 30 * MM, "handle_t": 36 * MM, "handle_lean_deg": 35.0, "mass": 0.21}


def _cyl(r, h, z0=0.0, sections=28):
    m = trimesh.creation.cylinder(radius=r, height=h, sections=sections)
    m.apply_translation((0, 0, z0 + h / 2))
    return m


def _cone(r0, r1, h, z0=0.0, sections=28):
    """Frustum from radius r0 at z0 to r1 at z0 + h (closed)."""
    a = np.linspace(0, 2 * np.pi, sections, endpoint=False)
    v = np.concatenate([np.stack([r0 * np.cos(a), r0 * np.sin(a), np.full(sections, z0)], 1),
                        np.stack([r1 * np.cos(a), r1 * np.sin(a), np.full(sections, z0 + h)], 1), [[0, 0, z0], [0, 0, z0 + h]]])
    f = []
    for i in range(sections):
        j = (i + 1) % sections
        f += [[i, j, sections + j], [i, sections + j, sections + i], [2 * sections, j, i], [2 * sections + 1, sections + i, sections + j]]
    return trimesh.Trimesh(v, np.array(f), process=False)


def _hull(points):
    return trimesh.convex.convex_hull(np.asarray(points, float))


def _rot_y(deg):
    a = np.radians(deg)
    T = np.eye(4)
    T[:3, :3] = [[np.cos(a), 0, np.sin(a)], [0, 1, 0], [-np.sin(a), 0, np.cos(a)]]
    return T


def flask_outline(inset=0.0):
    """The flask's plan (x, y) corner points: rectangle then the shoulder narrowing to the neck. inset shrinks it (the inside)."""
    F = FLASK
    L0, W, Ls, Ws = F["body_len"], F["width"] / 2 - inset, F["shoulder_len"], F["shoulder_width"] / 2 - inset * 0.6
    return [(inset, -W), (L0, -W), (L0 + Ls - inset, -Ws), (L0 + Ls - inset, Ws), (L0, W), (inset, W)]


def flask_inside_points():
    """Corner points of the flask's inside (a convex block): what the liquid's shape is cut from."""
    F = FLASK
    w = F["wall"]
    return np.array([(x, y, z) for x, y in flask_outline(w) for z in (w, F["height"] - w)])


def neck_axis():
    """(point where the neck leaves the shoulder, unit vector along the neck toward its mouth) in the flask's frame."""
    a = np.radians(FLASK["neck_up_deg"])
    return np.array(FLASK["neck_base"]), np.array([np.cos(a), 0.0, np.sin(a)])


def flask():
    F = FLASK
    body = _hull([(x, y, z) for x, y in flask_outline() for z in (0.0, F["height"])])
    b, d = neck_axis()
    T = np.eye(4)
    T[:3, :3] = _rot_y(90 - F["neck_up_deg"])[:3, :3]          # the cylinder's +z -> the neck's direction
    T[:3, 3] = b - d * 4 * MM
    neck = _cyl(F["neck_od"] / 2, F["neck_len"] + 4 * MM)
    neck.apply_transform(T)
    # the thread's ridges, for looks
    rings = []
    for k in range(3):
        r = _cyl(F["neck_od"] / 2 + 0.7 * MM, 1.2 * MM, z0=F["neck_len"] + 4 * MM - (3 + 3.2 * k) * MM)
        r.apply_transform(T)
        rings.append(r)
    return trimesh.util.concatenate([body, neck] + rings), [body, neck]


def cap():
    C = CAP
    body = _cyl(C["od"] / 2, C["len"], sections=24)
    ribs = []
    for k in range(12):                                         # grip ribs
        a = 2 * np.pi * k / 12
        r = trimesh.creation.box((1.6 * MM, 2.4 * MM, C["len"] * 0.8))
        T = trimesh.transformations.rotation_matrix(a, (0, 0, 1))
        T[:3, 3] = ((C["od"] / 2 + 0.4 * MM) * np.cos(a), (C["od"] / 2 + 0.4 * MM) * np.sin(a), C["len"] * 0.5)
        r.apply_transform(T)
        ribs.append(r)
    return trimesh.util.concatenate([body] + ribs), [_cyl(C["od"] / 2 + 0.8 * MM, C["len"], sections=16)]


def cap_mark():
    """A dark index bar on the cap's closed end, so that its turning shows in a picture."""
    C = CAP
    m = trimesh.creation.box((C["od"] / 2, 2.2 * MM, 0.5 * MM))
    m.apply_translation((C["od"] / 4, 0, C["len"] + 0.25 * MM))
    return m


def bottle():
    B = BOTTLE
    body = _cyl(B["body_r"], B["body_h"])
    sh = _cone(B["body_r"], B["neck_or"], B["shoulder_h"], z0=B["body_h"])
    neck = _cyl(B["neck_or"], B["neck_h"], z0=B["body_h"] + B["shoulder_h"])
    lip = _cyl(B["neck_or"] + 1.5 * MM, 3 * MM, z0=B["body_h"] + B["shoulder_h"] + B["neck_h"] - 3 * MM)
    col = [_cyl(B["body_r"], B["body_h"], sections=16), _cone(B["body_r"], B["neck_or"], B["shoulder_h"] + B["neck_h"], z0=B["body_h"], sections=16)]
    return trimesh.util.concatenate([body, sh, neck, lip]), col


def bottle_profile():
    """(z, inner radius) of the bottle's inside, for the liquid."""
    B = BOTTLE
    w = B["wall"]
    return [(w, B["body_r"] - w), (B["body_h"], B["body_r"] - w), (B["body_h"] + B["shoulder_h"], B["neck_ir"]), (B["body_h"] + B["shoulder_h"] + B["neck_h"], B["neck_ir"])]


def pipette():
    S = PIPETTE
    z1, z2 = S["tip_len"], S["len"] - S["mouth_len"]
    tip = _cone(S["tip_od"] / 2, S["body_od"] / 2, z1, sections=20)
    body = _cyl(S["body_od"] / 2, z2 - z1, z0=z1, sections=20)
    mouth = _cyl(S["mouth_od"] / 2, S["mouth_len"], z0=z2, sections=20)
    col = [_cone(S["tip_od"] / 2, S["body_od"] / 2, z1, sections=10), _cyl(S["body_od"] / 2, z2 - z1, z0=z1, sections=10), _cyl(S["mouth_od"] / 2, S["mouth_len"], z0=z2, sections=10)]
    return trimesh.util.concatenate([tip, body, mouth]), col


def pipette_marks():
    """Graduation rings (dark) and the orange band near the mouthpiece. Ring k (k = 1 .. 10) is where the pipette holds k ml
    counted from the tip's end, tapered tip included (the first day's rings started 4 mm above the taper and so read
    about 1 ml low: a driver could not tell 4 ml from 5). Thicker at 5 and 10."""
    S = PIPETTE
    prof = pipette_profile()
    zs = np.linspace(prof[0][0], prof[-1][0], 6000)
    rs = np.interp(zs, [q[0] for q in prof], [q[1] for q in prof])
    vol = np.concatenate([[0.0], np.cumsum(np.pi * ((rs[1:] + rs[:-1]) / 2) ** 2 * np.diff(zs))]) * 1e6       # ml below each height
    rings = []
    for k in range(1, 11):
        z = float(np.interp(k, vol, zs))
        rings.append(_cyl(S["body_od"] / 2 + 0.15 * MM, 1.0 * MM if k % 5 == 0 else 0.5 * MM, z0=z, sections=20))
    band = _cyl(S["mouth_od"] / 2 + 0.2 * MM, 9 * MM, z0=S["len"] - 20 * MM, sections=20)
    return trimesh.util.concatenate(rings), band


def pipette_profile():
    S = PIPETTE
    return [(0.5 * MM, S["tip_od"] / 2 - 0.9 * MM), (S["tip_len"], S["body_id"] / 2), (S["len"] - S["mouth_len"], S["body_id"] / 2)]


def wrapper():
    """(sleeve visual, sleeve collision pieces, end piece visual, end piece collision pieces), in the PIPETTE's frame."""
    W = WRAP
    r = W["od"] / 2
    z0, z1, z2 = -W["below_tip"], W["sleeve_top"], W["end_top"]
    sleeve = _cyl(r, z1 - z0, z0=z0, sections=16)
    end = _cyl(r * 1.02, z2 - z1, z0=z1, sections=16)
    # a flat sealed lip on the end piece: what a gripper pinches to tear it off
    lip = trimesh.creation.box((W["od"] * 1.5, 1.2 * MM, 14 * MM))
    lip.apply_translation((0, 0, z2 + 5 * MM))
    return sleeve, [_cyl(r, z1 - z0, z0=z0, sections=10)], trimesh.util.concatenate([end, lip]), [_cyl(r * 1.02, z2 - z1, z0=z1, sections=10), lip.copy()]


def controller():
    """Pistol-grip controller, shaped as it is held in use. Frame: origin at the middle of the nosepiece's opening; +z out
    of the nose (the way the pipette points: down and forward when in use); +x toward the BACK (the hand's side). The
    head lies along x on top of the nose; the handle hangs from the head's back end on the same side as the pipette,
    leaning handle_lean_deg away from it, so that with the nose 30 degrees off straight down the handle is upright.
    Returns (white body visual, blue parts visual, collision pieces, handle frame 4x4: origin at the handle's middle,
    z along the handle away from the head, y across its thin side)."""
    C = CTRL
    nose = _cone(C["nose_r"] * 0.62, C["nose_r"], C["nose_len"], z0=-C["nose_len"], sections=24)        # widens going back
    head = trimesh.creation.box((C["head_len"], C["head_w"], C["head_h"]))
    head.apply_translation((C["head_len"] / 2 - 14 * MM, 0, -C["nose_len"] - C["head_h"] / 2 + 6 * MM))
    H = _rot_y(C["handle_lean_deg"])                              # the handle's +z: mostly along the part's +z, leaning to +x
    attach = np.array([C["head_len"] - 14 * MM - C["handle_t"] / 2 - 4 * MM, 0.0, -C["nose_len"] - 6 * MM])
    H[:3, 3] = attach + H[:3, 2] * C["handle_len"] / 2
    handle = trimesh.creation.box((C["handle_t"], C["handle_w"], C["handle_len"]))
    handle.apply_transform(H)
    b1 = trimesh.creation.box((16 * MM, 12 * MM, 6 * MM))        # the two buttons on the handle's front, for looks
    T1 = H.copy()
    T1[:3, 3] = H[:3, 3] + H[:3, 0] * (-C["handle_t"] / 2 - 2 * MM) + H[:3, 2] * (-C["handle_len"] / 2 + 22 * MM)
    b1.apply_transform(T1 @ _rot_y(90))
    b2 = trimesh.creation.box((16 * MM, 12 * MM, 6 * MM))
    T2 = T1.copy()
    T2[:3, 3] = T1[:3, 3] + H[:3, 2] * 22 * MM
    b2.apply_transform(T2 @ _rot_y(90))
    col_nose = _cone(C["nose_r"] * 0.62, C["nose_r"], C["nose_len"], z0=-C["nose_len"], sections=12)
    return trimesh.util.concatenate([head, handle]), trimesh.util.concatenate([nose, b1, b2]), [col_nose, head.copy(), handle.copy()], H


def round_bar(r, length):
    """An upright round bar (the incubator's door handle), centred on its own origin."""
    return _cyl(r, length, z0=-length / 2, sections=24), [_cyl(r, length, z0=-length / 2, sections=12)]


def write():
    A.mkdir(parents=True, exist_ok=True)

    def save(name, visual, col=None):
        visual.export(A / f"{name}.obj")
        if col is not None:
            trimesh.util.concatenate(col).export(A / f"{name}_collision.obj")

    v, c = round_bar(0.011, 0.16); save("handle_bar", v, c)
    v, c = flask(); save("flask", v, c)
    v, c = cap(); save("flask_cap", v, c)
    cap_mark().export(A / "flask_cap_mark.obj")
    v, c = bottle(); save("bottle", v, c)
    v, c = pipette(); save("pipette", v, c)
    rings, band = pipette_marks()
    rings.export(A / "pipette_rings.obj")
    band.export(A / "pipette_band.obj")
    sv, sc, ev, ec = wrapper()
    save("wrap_sleeve", sv, sc)
    save("wrap_end", ev, ec)
    white, blue, col, H = controller()
    save("controller", white, col)
    blue.export(A / "controller_blue.obj")
    np.save(A / "controller_handle_frame.npy", H)
    print("wrote", sorted(p.name for p in A.iterdir()))


if __name__ == "__main__":
    write()
