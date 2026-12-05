r"""Two AgileX PiPER-X arms on the opposite sides of one lifting carriage, on a mast that travels along a floor rail.
Parametric CadQuery model: writes STEP files of every part that has to be machined, a STEP of the whole assembly
(bought parts as simple envelopes), and preview pictures.

    ..\.venv-cad\Scripts\python.exe fable_lab\robot_piperx\build_robot.py        (from biotech-lab-robotics)

Axes (mm): X along the floor rail (parallel to the bench front), Y towards the bench, Z up, floor at Z = 0.
The arms are ENVELOPES built from the maker's published joint offsets (piper_x_description.urdf), not the maker's
CAD: use them for space and reach only. Catalogue dimensions of rails, blocks and screw supports are the usual
HIWIN-pattern / BK-BF values and must be checked against the parts actually bought.
"""
import math
from pathlib import Path

import cadquery as cq

OUT = Path(__file__).resolve().parent
(OUT / "step").mkdir(exist_ok=True)
(OUT / "previews").mkdir(exist_ok=True)

# ---------------------------------------------------------------- parameters
BASE_L = 1600.0            # floor frame length (X)
GAUGE = 300.0              # X rails centre to centre (Y)
CROSS_L = 380.0            # cross beams (Y)
N_CROSS = 5
E = 40.0                   # extrusion module (4040 cross beams, 4080 long beams laid flat)
R20_H, R20_W, B20_H, B20_W, B20_L = 17.5, 20.0, 30.0, 44.0, 77.5      # HGR20 rail, HGH20CA block (H = rail seat to block top)
B20_PAT = (32.0, 36.0, 5.5)                                           # block bolt pattern across, along, clearance for M5
R15_H, R15_W, B15_H, B15_W, B15_L = 15.0, 15.0, 28.0, 34.0, 61.4      # HGR15 rail, HGH15CA block
B15_PAT = (26.0, 26.0, 4.5)                                           # M4
XC_L, XC_W, XC_T = 400.0, 380.0, 15.0     # X carriage plate
BLOCK_DX = 280.0                          # X blocks spacing along the rail
MAST_W, MAST_D, MAST_H = 160.0, 80.0, 1450.0      # 80x160 extrusion: 160 across X, 80 along Y
MAST_Y = -60.0                            # mast centre (Y) on the carriage: its front face is at MAST_Y + 40
ZRAIL_L, ZRAIL_DX, RISER = 1000.0, 110.0, 20.0     # Z rails length, spacing, riser bar under each rail (20 x 20 flat bar)
ZC_W, ZC_H, ZC_T = 220.0, 240.0, 12.0     # Z carriage plate
ZBLOCK_DZ = 150.0
Z_LIFT = 300.0                            # where the carriage is drawn (0 = lowest), stroke Z_STROKE
SIDE_T, SIDE_D, SIDE_H = 12.0, 150.0, 160.0       # shoulder side plates (YZ)
HEAD_W = 220.0                            # outer width of the head box over the side plates (X)
TIE_T = 10.0
ARM_PAT, ARM_HOLE, ARM_BASE = 70.0, 5.5, 90.0     # PiPER-X base: 4 x M5 on a 70 mm square; body drawn 90 mm across
J1_H, L2, L3, L4, L5, L_GRIP = 123.0, 285.0, 272.6, 76.9, 35.0, 135.0    # joint offsets from the URDF

Z_BEAM = E                                 # top of the cross beams
Z_LONG = 2 * E                             # top of the long beams
Z_XC = Z_LONG + B20_H                      # underside of the X carriage (110)
Z_MAST0 = Z_XC + XC_T                      # mast foot (125)
Z_STROKE = ZRAIL_L - ZC_H - 2 * 30.0       # 700
X_TRAVEL = BASE_L - XC_L - 2 * 50.0        # 1100


def box(x, y, z, cx=0.0, cy=0.0, z0=0.0):
    return cq.Workplane("XY").box(x, y, z, centered=(True, True, False)).translate((cx, cy, z0))


# ---------------------------------------------------------------- parts to machine (drawn in their own frames)
def x_carriage_plate():
    p = cq.Workplane("XY").box(XC_L, XC_W, XC_T, centered=(True, True, False))
    pts = [(sx * BLOCK_DX / 2 + dx * B20_PAT[1] / 2, sy * GAUGE / 2 + dy * B20_PAT[0] / 2)
           for sx in (-1, 1) for sy in (-1, 1) for dx in (-1, 1) for dy in (-1, 1)]
    p = p.faces(">Z").workplane().pushPoints(pts).cboreHole(B20_PAT[2], 9.5, 5.5)            # 16 x M5 into the blocks
    foot = [(sx * (MAST_W / 2 + 30), MAST_Y + sy * 20) for sx in (-1, 1) for sy in (-1, 1)] + \
           [(sx * 40, MAST_Y + sy * (MAST_D / 2 + 30)) for sx in (-1, 1) for sy in (-1, 1)]
    p = p.faces(">Z").workplane().pushPoints(foot).hole(8.5)                                  # 8 x M8 for the mast brackets
    p = p.faces(">Z").workplane().pushPoints([(sx * 12, sy * 17.5) for sx in (-1, 1) for sy in (-1, 1)]).hole(5.5)   # nut housing
    return p.edges("|Z").fillet(8)


def z_carriage_plate():
    p = cq.Workplane("XY").box(ZC_W, ZC_H, ZC_T, centered=(True, True, False))                # X, Z(as Y), thickness
    pts = [(sx * ZRAIL_DX / 2 + dx * B15_PAT[0] / 2, sz * ZBLOCK_DZ / 2 + dz * B15_PAT[1] / 2)
           for sx in (-1, 1) for sz in (-1, 1) for dx in (-1, 1) for dz in (-1, 1)]
    p = p.faces(">Z").workplane().pushPoints(pts).cboreHole(B15_PAT[2], 8.0, 4.5)             # 16 x M4 into the blocks
    p = p.faces(">Z").workplane().pushPoints([(sx * 12, sz * 17.5) for sx in (-1, 1) for sz in (-1, 1)]).hole(5.5)   # nut housing
    head = [(sx * (HEAD_W / 2 - SIDE_T / 2), sz * 60) for sx in (-1, 1) for sz in (-1, 0, 1)]
    p = p.faces(">Z").workplane().pushPoints(head).hole(6.6)                                  # 6 x M6 into the side plates' edges
    return p.edges("|Z").fillet(6)


def shoulder_plate():
    """One side of the head: the arm's base bolts to its outer face (4 x M5 through, from the inside)."""
    p = cq.Workplane("XY").box(SIDE_D, SIDE_H, SIDE_T, centered=(True, True, False))          # Y, Z(as Y), thickness
    c = (15.0, 0.0)                                                                           # arm centre on the plate
    p = p.faces(">Z").workplane().pushPoints([(c[0] + sx * ARM_PAT / 2, c[1] + sy * ARM_PAT / 2)
                                              for sx in (-1, 1) for sy in (-1, 1)]).hole(ARM_HOLE)
    p = p.faces(">Z").workplane().pushPoints([c]).hole(32.0)                                  # cable pass-through
    p = p.faces("<X").workplane(centerOption="CenterOfMass").pushPoints([(0, 0), (-60, 0), (60, 0)]).hole(5.0, 18)   # M6 tapped, to the Z carriage
    for face in (">Y", "<Y"):                                                                 # M5 tapped, to the tie plates
        p = p.faces(face).workplane(centerOption="CenterOfMass").pushPoints([(-45, 0), (45, 0)]).hole(4.2, 14)
    return p


def tie_plate():
    p = cq.Workplane("XY").box(HEAD_W, SIDE_D, TIE_T, centered=(True, True, False))
    pts = [(sx * (HEAD_W / 2 - SIDE_T / 2), sy * 45) for sx in (-1, 1) for sy in (-1, 1)]
    return p.faces(">Z").workplane().pushPoints(pts).cboreHole(5.5, 9.5, 5.5).edges("|Z").fillet(5)


def screw_riser():
    """Raises the X screw supports (BK12 / BF12, shaft 25 mm above their seat) to the nut housing under the carriage."""
    p = cq.Workplane("XY").box(60.0, 80.0, 25.0, centered=(True, True, False))
    p = p.faces(">Z").workplane().pushPoints([(0, -23), (0, 23)]).hole(5.0, 15)               # M6 tapped for the support
    return p.faces(">Z").workplane().pushPoints([(-20, -32), (20, -32), (-20, 32), (20, 32)]).cboreHole(6.6, 11, 6.5)


def rail_riser():
    p = cq.Workplane("XY").box(RISER, ZRAIL_L, RISER, centered=(True, True, False))
    n = int(ZRAIL_L // 60)
    return p.faces(">Z").workplane().pushPoints([(0, -ZRAIL_L / 2 + 20 + 60 * i) for i in range(n + 1)]).hole(4.5)


# ---------------------------------------------------------------- the arm as an envelope
def arm():
    """PiPER-X drawn in its base frame: base on Z = 0, joint 1 along +Z. Pose: reaching up and forward (+Y)."""
    a = box(ARM_BASE, ARM_BASE, 20).union(cq.Workplane("XY").circle(38).extrude(J1_H - 20).translate((0, 0, 20)))
    sh = cq.Vector(0, 0, J1_H)
    u = cq.Vector(0, math.cos(math.radians(55)), math.sin(math.radians(55)))                  # upper arm direction
    f = cq.Vector(0, math.cos(math.radians(-35)), math.sin(math.radians(-35)))                # forearm direction
    el = sh + u * L2
    wr = el + f * (L3 + L4 + L5)
    tip = wr + f * L_GRIP

    def rod(p0, p1, r):
        d = p1 - p0
        return cq.Solid.makeCylinder(r, d.Length, cq.Vector(*p0.toTuple()), d.normalized())

    a = a.union(cq.Workplane(obj=rod(sh, el, 27))).union(cq.Workplane(obj=rod(el, wr, 23)))
    a = a.union(cq.Workplane(obj=rod(wr, tip, 20)))
    for p in (sh, el, wr):
        a = a.union(cq.Workplane(obj=cq.Solid.makeSphere(33, cq.Vector(*p.toTuple()))))
    return a


# ---------------------------------------------------------------- assembly
def col(r, g, b):
    return cq.Color(r, g, b, 1.0)


ALU, STEEL, DARK, PLATE, ARMC, MOTOR = col(.78, .80, .82), col(.55, .57, .60), col(.2, .2, .22), col(.35, .55, .8), col(.93, .93, .95), col(.15, .15, .15)


def assembly(x_pos=0.0, lift=Z_LIFT):
    A = cq.Assembly(name="piperx_dual_arm_rail_column")
    # ---- common base on the floor
    base = cq.Assembly(name="floor_base")
    for i in range(N_CROSS):
        x = -BASE_L / 2 + E / 2 + i * (BASE_L - E) / (N_CROSS - 1)
        base.add(box(E, CROSS_L, E, x, 0, 0), name=f"cross_beam_4040_{i}", color=ALU)
        for sy in (-1, 1):
            base.add(cq.Workplane("XY").circle(25).extrude(-30).translate((x, sy * (CROSS_L / 2 - 30), 0)), name=f"foot_{i}_{sy}", color=DARK)
    for sy in (-1, 1):
        base.add(box(BASE_L, 2 * E, E, 0, sy * GAUGE / 2, Z_BEAM), name=f"long_beam_4080_{sy}", color=ALU)
        base.add(box(BASE_L - 20, R20_W, R20_H, 0, sy * GAUGE / 2, Z_LONG), name=f"rail_HGR20_{sy}", color=STEEL)
    zs = Z_XC - 20.0                                                         # X screw axis height (90)
    base.add(cq.Workplane("YZ").circle(8).extrude(BASE_L - 160).translate((-BASE_L / 2 + 80, 0, zs)), name="ballscrew_SFU1610", color=STEEL)
    for sx, nm in ((-1, "BK12"), (1, "BF12")):
        x = sx * (BASE_L / 2 - E / 2)
        base.add(screw_riser().translate((x, 0, Z_BEAM)), name=f"screw_riser_{nm}", color=PLATE)
        base.add(box(25, 60, 43, x, 0, Z_BEAM + 25), name=f"support_{nm}", color=DARK)
    base.add(box(76, 57, 57, -BASE_L / 2 - 60, 0, zs - 28.5), name="x_motor_nema23", color=MOTOR)
    A.add(base, name="floor_base")
    # ---- travelling part
    T = cq.Assembly(name="carriage_and_column")
    for sx in (-1, 1):
        for sy in (-1, 1):
            T.add(box(B20_L, B20_W, B20_H - 4.6, sx * BLOCK_DX / 2, sy * GAUGE / 2, Z_LONG + 4.6), name=f"block_HGH20CA_{sx}_{sy}", color=DARK)
    T.add(x_carriage_plate().translate((0, 0, Z_XC)), name="x_carriage_plate", color=PLATE)
    T.add(box(42, 40, 40, 0, 0, Z_XC - 40), name="x_nut_housing_DSG16H", color=DARK)
    T.add(box(MAST_W, MAST_D, MAST_H, 0, MAST_Y, Z_MAST0), name="mast_80x160", color=ALU)
    for sx in (-1, 1):
        T.add(box(40, 80, 80, sx * (MAST_W / 2 + 20), MAST_Y, Z_MAST0), name=f"mast_bracket_side_{sx}", color=ALU)
    T.add(box(120, 40, 80, 0, MAST_Y - MAST_D / 2 - 20, Z_MAST0), name="mast_bracket_rear", color=ALU)
    yf = MAST_Y + MAST_D / 2                                                 # mast front face
    z0 = Z_MAST0 + 400.0                                                     # Z rails start
    for sx in (-1, 1):
        T.add(rail_riser().rotate((0, 0, 0), (1, 0, 0), 90).translate((sx * ZRAIL_DX / 2, yf + RISER, z0 + ZRAIL_L / 2)), name=f"rail_riser_{sx}", color=PLATE)
        T.add(box(R15_W, R15_H, ZRAIL_L, sx * ZRAIL_DX / 2, yf + RISER + R15_H / 2, z0), name=f"rail_HGR15_{sx}", color=STEEL)
    T.add(cq.Workplane("XY").circle(8).extrude(ZRAIL_L - 60).translate((0, yf + 25, z0 + 20)), name="ballscrew_SFU1605", color=STEEL)
    T.add(box(60, 43, 25, 0, yf + 21.5, z0 - 15), name="support_BF12_z", color=DARK)
    T.add(box(60, 43, 25, 0, yf + 21.5, z0 + ZRAIL_L - 20), name="support_BK12_z", color=DARK)
    T.add(box(57, 57, 100, 0, yf + 25, z0 + ZRAIL_L + 30), name="z_motor_nema23_with_brake", color=MOTOR)
    A.add(T, name="carriage_and_column", loc=cq.Location(cq.Vector(x_pos, 0, 0)))
    # ---- lifting head with the two arms
    Hd = cq.Assembly(name="lifting_head")
    yc = yf + RISER + B15_H                                                  # back of the Z carriage plate
    zc = z0 + 30.0 + ZC_H / 2 + lift                                         # carriage centre height
    for sx in (-1, 1):
        for sz in (-1, 1):
            Hd.add(box(B15_W, B15_H - 4.3, B15_L, sx * ZRAIL_DX / 2, yf + RISER + 4.3 + (B15_H - 4.3) / 2, zc + sz * ZBLOCK_DZ / 2 - B15_L / 2),
                   name=f"block_HGH15CA_{sx}_{sz}", color=DARK)
    Hd.add(box(40, 20, 42, 0, yc - 10, zc - 21), name="z_nut_housing_DSG16H", color=DARK)
    Hd.add(z_carriage_plate().rotate((0, 0, 0), (1, 0, 0), 90).translate((0, yc + ZC_T, zc)), name="z_carriage_plate", color=PLATE)
    yh = yc + ZC_T + SIDE_D / 2                                              # head box centre (Y)
    for sx in (-1, 1):
        sp = shoulder_plate().rotate((0, 0, 0), (1, 0, 0), 90).rotate((0, 0, 0), (0, 0, 1), 90 * sx)
        Hd.add(sp.translate((sx * (HEAD_W / 2 - (SIDE_T if sx > 0 else 0)) + (0 if sx > 0 else 0), yh, zc)), name=f"shoulder_plate_{'right' if sx > 0 else 'left'}", color=PLATE)
        arm_solid = arm().rotate((0, 0, 0), (0, 1, 0), 90 * sx)               # joint 1 along +-X, arm reaching +Y and up
        Hd.add(arm_solid.translate((sx * HEAD_W / 2, yh + 15, zc)), name=f"piper_x_{'right' if sx > 0 else 'left'}_ENVELOPE", color=ARMC)
    for sz in (-1, 1):
        Hd.add(tie_plate().translate((0, yh, zc + sz * (SIDE_H / 2) - (0 if sz > 0 else TIE_T))), name=f"tie_plate_{'top' if sz > 0 else 'bottom'}", color=PLATE)
    A.add(Hd, name="lifting_head", loc=cq.Location(cq.Vector(x_pos, 0, 0)))
    return A, {"shoulder_height_low": zc - lift, "shoulder_height_high": zc - lift + Z_STROKE, "head_front_y": yh + SIDE_D / 2,
               "arm_base_y": yh + 15, "shoulder_x": HEAD_W / 2 + J1_H, "top_z": z0 + ZRAIL_L + 130}


def main():
    parts = {"x_carriage_plate": x_carriage_plate(), "z_carriage_plate": z_carriage_plate(), "shoulder_plate": shoulder_plate(),
             "tie_plate": tie_plate(), "screw_riser": screw_riser(), "rail_riser": rail_riser()}
    for n, p in parts.items():
        cq.exporters.export(p, str(OUT / "step" / f"{n}.step"))
        cq.exporters.export(p, str(OUT / "step" / f"{n}.stl"), tolerance=0.05)
    A, info = assembly()
    A.save(str(OUT / "step" / "assembly_piperx_dual_arm.step"))
    for nm, (xp, lf) in {"low_left": (-X_TRAVEL / 2, 0.0), "high_right": (X_TRAVEL / 2, Z_STROKE)}.items():
        assembly(xp, lf)[0].save(str(OUT / "step" / f"assembly_pose_{nm}.step"))
    cq.exporters.export(A.toCompound(), str(OUT / "previews" / "assembly.stl"), tolerance=0.3)
    import json
    info.update(x_travel=X_TRAVEL, z_stroke=Z_STROKE, base_footprint=[BASE_L, CROSS_L], carriage_top=Z_MAST0)
    (OUT / "dimensions.json").write_text(json.dumps({k: (round(v, 1) if isinstance(v, float) else v) for k, v in info.items()}, indent=1))
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
