"""Build the scene-2 parts as solids (CadQuery) and write STEP (CAD, mm) + OBJ (simulator, metres) for each.

    tube            1.5 mL snap-cap tube body. z = 0 at the tip, +z along the axis.
    tube_lid        its hinged lid, drawn closed in the tube's frame
    rack            10 x 10 dense rack. z = 0 on the bench, grid centred on the origin.
    cf_housing      centrifuge body with the rotor chamber cut out. Origin: front-left-bottom corner, y to the back.
    cf_bowl         dark liner of the rotor chamber (same frame as the housing)
    cf_rotor        24-place fixed-angle rotor. Origin on the rotation axis at the rotor's top rim, z up.
    cf_lid          lid, drawn CLOSED in the housing's frame; it turns about the hinge line (params.CF_HINGE_Y, CF_DECK_H)
    cf_knobs        the two dials and the display on the front panel (housing frame)
    finger          one slim fingertip. z = 0 at the mounting face, +z to the tip, gripping face in the plane y = 0.

Usage (from the repo root; .venv-cad has cadquery):
    ..\\.venv-cad\\Scripts\\python.exe fable_lab\\scene_v2\\cad\\build.py [part ...]
"""
import math
import sys
from pathlib import Path

import cadquery as cq
import trimesh

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import params as P  # noqa: E402

OUT = HERE.parent / "assets"
OUT.mkdir(exist_ok=True)


def revolve(points):
    """Solid of revolution about z from (r, z) points."""
    return cq.Workplane("XZ").polyline(points).close().revolve(360, (0, 0, 0), (0, 1, 0))


# ------------------------------------------------------------------------------------------------ tube
def _arc(r, z0, n=5):
    """Rounded end: from the axis at height z0 out to radius r, rising by r."""
    return [(r * math.sin(math.pi / 2 * k / n), z0 + r * (1 - math.cos(math.pi / 2 * k / n))) for k in range(n + 1)]


def tube_body_profile(grow=0.0):
    """(r, z) outline of the tube's outside from the tip's centre up to the straight body (no rim).
    grow > 0 offsets it outward (the seats that hold a tube)."""
    rt, rc, rb = P.TUBE_TIP_OD / 2, P.TUBE_CONE_TOP_OD / 2 + grow, P.TUBE_BODY_OD / 2 + grow
    tip = [(r + grow * (r / rt), z - grow) for r, z in _arc(rt, 0.0)]
    return tip + [(rc, P.TUBE_CONE_H), (rb, P.TUBE_CONE_H + 1.0)]


def tube():
    L, rr, rb = P.TUBE_LENGTH, P.TUBE_RIM_OD / 2, P.TUBE_BODY_OD / 2
    outer = tube_body_profile() + [(rb, L - P.TUBE_RIM_H), (rr, L - P.TUBE_RIM_H), (rr, L)]
    return revolve(outer + [(r, z) for z, r in reversed(tube_inner_profile())])


def tube_inner_profile():
    """(z, r) knots of the liquid space, bottom upward -- also what liquids.py needs."""
    z0 = P.TUBE_LENGTH - P.TUBE_INNER_DEPTH
    ri = P.TUBE_TIP_OD / 2 - 0.9
    return [(z, r) for r, z in _arc(ri, z0)] + [(P.TUBE_CONE_H, P.TUBE_CONE_TOP_ID / 2), (P.TUBE_LENGTH, P.TUBE_MOUTH_ID / 2)]


def tube_lid():
    """The snap lid, drawn CLOSED in the tube's frame. It turns about the line through
    (-LID_HINGE_X, 0, TUBE_LENGTH) parallel to y; the tab points to +x."""
    L = P.TUBE_LENGTH
    plate = cq.Workplane("XY").workplane(offset=L).circle(P.LID_PLATE_OD / 2).extrude(P.LID_PLATE_H)
    plug = cq.Workplane("XY").workplane(offset=L - P.LID_PLUG_H).circle(P.LID_PLUG_OD / 2).circle(P.LID_PLUG_OD / 2 - 1.0).extrude(P.LID_PLUG_H)
    top = L + P.LID_PLATE_H
    tab = cq.Workplane("XY").workplane(offset=top - P.LID_TAB_H).center((4.0 + P.LID_TAB_REACH) / 2, 0).rect(P.LID_TAB_REACH - 4.0, P.LID_TAB_W).extrude(P.LID_TAB_H)
    x0 = -(P.LID_HINGE_X + 1.0)
    strap = cq.Workplane("XY").workplane(offset=L + 0.1).center((x0 - 4.0) / 2, 0).rect(-4.0 - x0, P.LID_HINGE_W).extrude(0.7)
    loop = cq.Workplane("XY").workplane(offset=L - 1.5).center(x0 + 0.4, 0).rect(0.8, P.LID_HINGE_W).extrude(2.3)
    return plate.union(plug).union(tab).union(strap).union(loop)


# ------------------------------------------------------------------------------------------------ rack
def rack_slot_xy(r, c):
    return ((c - (P.RACK_N - 1) / 2) * P.RACK_PITCH, (r - (P.RACK_N - 1) / 2) * P.RACK_PITCH)


def rack():
    side = (P.RACK_N - 1) * P.RACK_PITCH + P.RACK_HOLE_D + 2 * P.RACK_MARGIN
    body = cq.Workplane("XY").box(side, side, P.RACK_HEIGHT, centered=(True, True, False)).edges("|Z").fillet(5.0)
    tip_z = P.RACK_HEIGHT + P.RACK_TUBE_ABOVE - P.TUBE_LENGTH           # where a seated tube's tip is
    assert tip_z >= P.RACK_FLOOR - 1e-6, "tube would go through the rack's base"
    g = (P.RACK_HOLE_D - P.TUBE_BODY_OD) / 2
    seat = [(r, z + tip_z) for r, z in tube_body_profile(g)] + [(P.RACK_HOLE_D / 2, P.RACK_HEIGHT + 1.0), (0.0, P.RACK_HEIGHT + 1.0)]
    cutter = revolve(seat).val()
    pts = [rack_slot_xy(r, c) for r in range(P.RACK_N) for c in range(P.RACK_N)]
    holes = cq.Workplane("XY").pushPoints(pts).eachpoint(lambda loc: cutter.moved(loc), combine=True)
    return body.cut(holes)


def stand():
    sx, sy, sz = P.STAND_SIZE
    body = cq.Workplane("XY").box(sx, sy, sz, centered=(True, True, False)).edges("|Z").fillet(3.0)
    tip_z = sz + P.STAND_TUBE_ABOVE - P.TUBE_LENGTH
    g = (P.RACK_HOLE_D - P.TUBE_BODY_OD) / 2
    seat = [(r, z + tip_z) for r, z in tube_body_profile(g)] + [(P.RACK_HOLE_D / 2, sz + 1.0), (0.0, sz + 1.0)]
    cutter = revolve(seat).val()
    holes = cq.Workplane("XY").pushPoints([(-P.STAND_PITCH / 2, 0), (P.STAND_PITCH / 2, 0)]).eachpoint(lambda loc: cutter.moved(loc), combine=True)
    return body.cut(holes)


# ------------------------------------------------------------------------------------------------ centrifuge
def rotor_frame():
    """Rotor geometry in its own frame (origin on the axis at the top rim, z up):
    entry point radius and height of every bore on the conical face, and the face's half width."""
    s, c = math.sin(math.radians(P.ROTOR_ANGLE)), math.cos(math.radians(P.ROTOR_ANGLE))
    depth = P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE              # tube tip below the face, along the bore
    half = P.ROTOR_FACE_HALF                                # half width of the conical face, along its slope
    r_e = P.ROTOR_MAX_R - depth * s
    z_e = -half * s
    return dict(s=s, c=c, depth=depth, half=half, r_e=r_e, z_e=z_e)


def rotor_bores():
    """[(entry point xyz, unit axis pointing out of the bore)] in the rotor's frame."""
    f = rotor_frame()
    out = []
    for i in range(P.ROTOR_N):
        a = 2 * math.pi * i / P.ROTOR_N
        out.append(((f["r_e"] * math.cos(a), f["r_e"] * math.sin(a), f["z_e"]),
                    (-f["s"] * math.cos(a), -f["s"] * math.sin(a), f["c"])))
    return out


def cf_rotor():
    f = rotor_frame()
    s, c, half = f["s"], f["c"], f["half"]
    r_in, z_in = f["r_e"] - half * c, f["z_e"] - half * s          # lower inner edge of the conical face
    r_out = f["r_e"] + half * c                                    # upper outer edge, at z = 0
    R = P.ROTOR_OD / 2
    z_bot = f["z_e"] - f["depth"] * c - (P.ROTOR_BORE_D / 2) * s - 4.0
    hub = P.ROTOR_HUB_D / 2
    prof = [(0.0, z_in + 14.0), (hub, z_in + 14.0), (hub, z_in), (r_in, z_in), (r_out, 0.0), (R - 3.0, 0.0), (R, -3.0),
            (R, z_bot + 6.0), (R - 6.0, z_bot), (0.0, z_bot)]
    body = revolve(prof)
    # bore: a seat with the tube's own outline, 0.2 mm larger, tip at depth along the axis
    g = (P.ROTOR_BORE_D - P.TUBE_BODY_OD) / 2
    seat = tube_body_profile(g) + [(P.ROTOR_BORE_D / 2, f["depth"] + 30.0), (0.0, f["depth"] + 30.0)]
    cutter = revolve(seat).val()                                    # z = 0 at the tube's tip, +z out of the bore
    cut = None
    for (e, ax) in rotor_bores():
        tip = cq.Vector(*e) - cq.Vector(*ax) * f["depth"]
        zdir = cq.Vector(*ax)
        xdir = cq.Vector(-ax[1], ax[0], 0.0)                        # tangential
        solid = cutter.located(cq.Location(cq.Plane(origin=tip, xDir=xdir, normal=zdir)))
        cut = solid if cut is None else cut.fuse(solid)
    return body.cut(cq.Workplane("XY").add(cut))


def _housing_block():
    W, D, Hd, H = P.CF_W, P.CF_D, P.CF_DECK_H, P.CF_H
    # side outline (y, z): front panel slopes back from the foot of the panel to the deck
    side = [(0.0, 0.0), (D, 0.0), (D, H), (P.CF_HINGE_Y, H), (P.CF_HINGE_Y, Hd), (P.CF_PANEL_DROP, Hd), (0.0, Hd - P.CF_PANEL_H)]
    body = cq.Workplane("YZ").polyline(side).close().extrude(W)
    return body.edges("|Y").fillet(12.0)


def cf_housing():
    body = _housing_block()
    cx, cy = P.CF_W / 2, P.CF_BOWL_CENTER_Y
    chamber = cq.Workplane("XY").workplane(offset=P.CF_DECK_H - P.CF_BOWL_DEPTH).center(cx, cy).circle(P.CF_BOWL_D / 2 + 2.0).extrude(P.CF_BOWL_DEPTH + 1.0)
    return body.cut(chamber)


def cf_bowl():
    cx, cy = P.CF_W / 2, P.CF_BOWL_CENTER_Y
    z0 = P.CF_DECK_H - P.CF_BOWL_DEPTH
    outer = cq.Workplane("XY").workplane(offset=z0).center(cx, cy).circle(P.CF_BOWL_D / 2 + 2.0).extrude(P.CF_BOWL_DEPTH)
    inner = cq.Workplane("XY").workplane(offset=z0 + 2.0).center(cx, cy).circle(P.CF_BOWL_D / 2).extrude(P.CF_BOWL_DEPTH)
    lip = cq.Workplane("XY").workplane(offset=P.CF_DECK_H).center(cx, cy).circle(P.CF_BOWL_D / 2 + 9.0).circle(P.CF_BOWL_D / 2).extrude(1.5)
    shaft = cq.Workplane("XY").workplane(offset=z0 + 2.0).center(cx, cy).circle(12.0).extrude(
        P.CF_BOWL_DEPTH - 2.0 - P.ROTOR_TOP_BELOW_DECK - rotor_height())
    return outer.cut(inner).union(lip).union(shaft)


def rotor_height():
    f = rotor_frame()
    return -(f["z_e"] - f["depth"] * f["c"] - (P.ROTOR_BORE_D / 2) * f["s"] - 4.0)


def cf_lid():
    W, Hd, H = P.CF_W, P.CF_DECK_H, P.CF_H
    y1 = P.CF_HINGE_Y
    side = [(P.CF_PANEL_DROP, Hd), (y1, Hd), (y1, H), (P.CF_PANEL_DROP + 30.0, H), (P.CF_PANEL_DROP, H - 18.0)]
    lid = cq.Workplane("YZ").polyline(side).close().extrude(W).edges("|Y").fillet(10.0)
    # underside recess over the rotor chamber, as in the photo
    recess = cq.Workplane("XY").workplane(offset=Hd - 1.0).center(W / 2, P.CF_BOWL_CENTER_Y).circle(P.CF_BOWL_D / 2 + 6.0).extrude(16.0)
    return lid.cut(recess)


def cf_knobs():
    W = P.CF_W
    # the panel's plane: through (y = 0, z = deck - panel height) and (y = panel drop, z = deck)
    y0, z0 = 0.0, P.CF_DECK_H - P.CF_PANEL_H
    dy, dz = P.CF_PANEL_DROP, P.CF_PANEL_H
    n = math.hypot(dy, dz)
    normal = cq.Vector(0.0, -dz / n, dy / n)
    up = cq.Vector(0.0, dy / n, dz / n)
    out = None
    for x, t, kind in ((W / 2 - 55.0, 0.32, "knob"), (W / 2 + 55.0, 0.32, "knob"), (W / 2, 0.68, "display")):
        origin = cq.Vector(x, y0 + dy * t, z0 + dz * t)
        wp = cq.Workplane(cq.Plane(origin=origin, xDir=cq.Vector(1, 0, 0), normal=normal))
        part = wp.circle(15.0).extrude(14.0) if kind == "knob" else wp.rect(120.0, 22.0).extrude(1.5)
        out = part if out is None else out.union(part)
    del up
    return out


# ------------------------------------------------------------------------------------------------ fingertip
def finger():
    """z = 0 at the mounting face, +z to the tip. The gripping pad (last FINGER_PAD_H) has its face in the plane y = 0;
    everything above it stands back by FINGER_RELIEF."""
    rl = P.FINGER_RELIEF

    def rect(w, y0, y1, z):
        return cq.Workplane("XY").workplane(offset=z).polyline([(-w / 2, y0), (w / 2, y0), (w / 2, y1), (-w / 2, y1)]).close()

    z1 = 25.0                                                    # end of the root block
    z2 = P.FINGER_LEN - P.FINGER_TIP_LEN                         # start of the slim part
    z3 = P.FINGER_LEN - P.FINGER_PAD_H                           # start of the pad
    y_slim = rl + P.FINGER_TIP_T
    root = rect(P.FINGER_ROOT_W, rl, rl + P.FINGER_ROOT_T, 0.0).extrude(z1)
    mid = rect(P.FINGER_ROOT_W, rl, rl + P.FINGER_ROOT_T, z1).workplane(offset=z2 - z1).polyline(
        [(-P.FINGER_TIP_W / 2, rl), (P.FINGER_TIP_W / 2, rl), (P.FINGER_TIP_W / 2, y_slim), (-P.FINGER_TIP_W / 2, y_slim)]).close().loft()
    slim = rect(P.FINGER_TIP_W, rl, y_slim, z2).extrude(z3 - z2)
    pad = rect(P.FINGER_TIP_W, 0.0, y_slim, z3).extrude(P.FINGER_PAD_H)
    return root.union(mid).union(slim).union(pad)


PARTS = {"tube": tube, "tube_lid": tube_lid, "rack": rack, "stand": stand, "cf_housing": cf_housing, "cf_bowl": cf_bowl,
         "cf_rotor": cf_rotor, "cf_lid": cf_lid, "cf_knobs": cf_knobs, "finger": finger}

TESSELLATION = {"rack": (0.08, 0.45), "cf_rotor": (0.05, 0.35)}      # (linear mm, angular rad); default (0.02, 0.15)


def _ring(r, z, n):
    return [(r * math.cos(2 * math.pi * k / n), r * math.sin(2 * math.pi * k / n), z) for k in range(n)]


def _hull(points):
    return trimesh.Trimesh(vertices=[[c * 0.001 for c in pt] for pt in points]).convex_hull


def _box_pts(x0, x1, y0, y1, z0, z1):
    return [(x, y, z) for x in (x0, x1) for y in (y0, y1) for z in (z0, z1)]


def collision_meshes():
    """Low-poly convex pieces for the moving parts (PhysX convex hulls hold at most 64 vertices; vertices lie ON the
    true surface, so the pieces are never larger than the part). One OBJ per part, pieces not joined."""
    L = P.TUBE_LENGTH
    rt, rc, rb, rr = P.TUBE_TIP_OD / 2, P.TUBE_CONE_TOP_OD / 2, P.TUBE_BODY_OD / 2, P.TUBE_RIM_OD / 2
    body = _hull(_ring(rt * 0.5, 0.4, 12) + _ring(rt, rt, 12) + _ring(rc, P.TUBE_CONE_H, 12) + _ring(rb, L - P.TUBE_RIM_H, 12))
    rim = _hull(_ring(rr, L - P.TUBE_RIM_H, 16) + _ring(rr, L, 16))
    trimesh.util.concatenate([body, rim]).export(str(OUT / "tube_collision.obj"))
    top = L + P.LID_PLATE_H
    plate = _hull(_ring(P.LID_PLATE_OD / 2, L, 16) + _ring(P.LID_PLATE_OD / 2, top, 16))
    tab = _hull(_box_pts(4.0, P.LID_TAB_REACH, -P.LID_TAB_W / 2, P.LID_TAB_W / 2, top - P.LID_TAB_H, top))
    x0 = -(P.LID_HINGE_X + 1.0)
    strap = _hull(_box_pts(x0, -4.0, -P.LID_HINGE_W / 2, P.LID_HINGE_W / 2, L + 0.1, L + 0.8))
    trimesh.util.concatenate([plate, tab, strap]).export(str(OUT / "tube_lid_collision.obj"))
    print("collision: tube (2 pieces, %d + %d vertices), tube_lid (3 pieces)" % (len(body.vertices), len(rim.vertices)), flush=True)


def main():
    names = sys.argv[1:] or list(PARTS)
    collision_meshes()
    for name in names:
        solid = PARTS[name]()
        cq.exporters.export(solid, str(OUT / f"{name}.step"))
        stl = OUT / f"{name}.stl"
        tol, ang = TESSELLATION.get(name, (0.02, 0.15))
        cq.exporters.export(solid, str(stl), tolerance=tol, angularTolerance=ang)
        m = trimesh.load(str(stl), force="mesh")
        vol = solid.val().Volume()
        m.apply_scale(0.001)
        m.export(str(OUT / f"{name}.obj"))
        stl.unlink()
        e = m.extents * 1000
        print(f"{name:11s} {e[0]:7.1f} x {e[1]:7.1f} x {e[2]:7.1f} mm  volume {vol / 1000:8.1f} cm3  faces {len(m.faces):6d}  watertight {m.is_watertight}", flush=True)


if __name__ == "__main__":
    main()
