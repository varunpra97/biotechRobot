r"""Variant 2: two PiPER-X arms on the left and right faces of a head on top of a TELESCOPIC LIFTING COLUMN
(the "hydraulic-like" column of the scene-2 simulation: an inner tube rising out of an outer one, electric), on a
wheeled MOBILE BASE instead of the floor rail.

    ..\.venv-cad\Scripts\python.exe fable_lab\robot_piperx\build_mobile.py        (from biotech-lab-robotics)

Axes (mm): X left-right, Y towards the bench (front of the robot), Z up, floor at Z = 0.
The mobile base and the lifting column are ENVELOPES with typical catalogue sizes, not a maker's CAD: the two plates
that join them to the rest (column foot plate, column top plate) must be re-drilled to the units actually bought.
The arms are envelopes from the maker's joint offsets, as in build_robot.py.
"""
import json
from pathlib import Path

import cadquery as cq

import build_robot as R

OUT = Path(__file__).resolve().parent
(OUT / "step_mobile").mkdir(exist_ok=True)

# ---------------------------------------------------------------- parameters
CH_L, CH_W, CH_H, CH_CLEAR = 700.0, 520.0, 230.0, 60.0     # chassis length (Y), width (X), body height, ground clearance
WHEEL_D, WHEEL_W = 152.0, 60.0                             # four 6 inch mecanum / omni wheels
DECK_T = 8.0                                               # top deck plate
COL_Y = 200.0                                              # column near the front edge so the arms reach over the bench
STAGES = [(180.0, 180.0), (155.0, 155.0), (130.0, 130.0)]  # outer, middle, inner tube cross-sections
COL_RETRACTED, COL_STROKE = 620.0, 650.0                   # typical 3-stage column: closed length, stroke
FOOT = (260.0, 260.0, 12.0)                                # column foot plate on the chassis floor
TOP = (220.0, 220.0, 12.0)                                 # column top plate under the head
COL_Z0 = CH_CLEAR + 30.0                                   # column stands on the chassis floor, sunk into the body
LIFT = 325.0                                               # how far the column is drawn extended (0..COL_STROKE)
HEAD_W, SIDE_D, SIDE_H, SIDE_T, TIE_T = R.HEAD_W, R.SIDE_D, R.SIDE_H, R.SIDE_T, R.TIE_T


def box(x, y, z, cx=0.0, cy=0.0, z0=0.0):
    return cq.Workplane("XY").box(x, y, z, centered=(True, True, False)).translate((cx, cy, z0))


# ---------------------------------------------------------------- parts to machine
def column_foot_plate():
    p = cq.Workplane("XY").box(*FOOT, centered=(True, True, False))
    p = p.faces(">Z").workplane().rect(140, 140, forConstruction=True).vertices().cboreHole(9.0, 15, 8.5)      # 4 x M8 into the column foot (CHECK pattern)
    p = p.faces(">Z").workplane().rect(220, 220, forConstruction=True).vertices().hole(8.5)                    # 4 x M8 to the chassis floor / cross members
    return p.edges("|Z").fillet(10)


def column_top_plate():
    p = cq.Workplane("XY").box(*TOP, centered=(True, True, False))
    p = p.faces(">Z").workplane().rect(90, 90, forConstruction=True).vertices().cboreHole(6.6, 11, 6.5)        # 4 x M6 into the column top (CHECK pattern)
    pts = [(sx * (HEAD_W / 2 - SIDE_T / 2), sy * 45) for sx in (-1, 1) for sy in (-1, 0, 1)]
    p = p.faces(">Z").workplane().pushPoints(pts).hole(5.5)                                                    # 6 x M5 up into the shoulder plates
    return p.faces(">Z").workplane().hole(40.0).edges("|Z").fillet(8)                                          # cable pass-through


def shoulder_plate():
    """As in variant 1, but bolted from below (column top plate) and from above (tie plate)."""
    p = cq.Workplane("XY").box(SIDE_D, SIDE_H, SIDE_T, centered=(True, True, False))
    p = p.faces(">Z").workplane().pushPoints([(sx * R.ARM_PAT / 2, sy * R.ARM_PAT / 2) for sx in (-1, 1) for sy in (-1, 1)]).hole(R.ARM_HOLE)
    p = p.faces(">Z").workplane().hole(32.0)
    for face in (">Y", "<Y"):                                                                                  # M5 tapped: top (tie plate) and bottom (column top plate)
        p = p.faces(face).workplane(centerOption="CenterOfMass").pushPoints([(-45, 0), (0, 0), (45, 0)]).hole(4.2, 14)
    return p


def deck_plate():
    p = cq.Workplane("XY").box(CH_W, CH_L, DECK_T, centered=(True, True, False))
    p = p.faces(">Z").workplane().center(0, COL_Y).rect(STAGES[0][0] + 12, STAGES[0][1] + 12).cutThruAll()     # the column passes through
    p = p.faces(">Z").workplane().rect(CH_W - 40, CH_L - 40, forConstruction=True).vertices().hole(6.6)
    return p.edges("|Z").fillet(15)


# ---------------------------------------------------------------- assembly
def assembly(lift=LIFT):
    A = cq.Assembly(name="piperx_dual_arm_mobile")
    alu, dark, plate, armc, tyre = R.ALU, R.DARK, R.PLATE, R.ARMC, R.col(.1, .1, .1)
    B = cq.Assembly(name="mobile_base_ENVELOPE")
    B.add(box(CH_W, CH_L, CH_H, 0, 0, CH_CLEAR), name="chassis_body", color=R.col(.30, .32, .36))
    for sx in (-1, 1):
        for sy in (-1, 1):
            w = cq.Workplane("YZ").circle(WHEEL_D / 2).extrude(WHEEL_W).translate((sx * (CH_W / 2 + 5) - (WHEEL_W if sx < 0 else 0), sy * (CH_L / 2 - 110), WHEEL_D / 2))
            B.add(w, name=f"wheel_{sx}_{sy}", color=tyre)
    B.add(deck_plate().translate((0, 0, CH_CLEAR + CH_H)), name="deck_plate", color=plate)
    A.add(B, name="mobile_base")
    C = cq.Assembly(name="lifting_column_ENVELOPE")
    C.add(column_foot_plate().translate((0, COL_Y, COL_Z0)), name="column_foot_plate", color=plate)
    z = COL_Z0 + FOOT[2]
    seg = COL_RETRACTED - 20.0
    for i, (sx, sy) in enumerate(STAGES):
        dz = lift * i / (len(STAGES) - 1)
        C.add(box(sx, sy, seg, 0, COL_Y, z + dz + 10 * i), name=f"column_stage_{i}", color=alu if i else R.col(.6, .62, .65))
    ztop = z + lift + COL_RETRACTED
    C.add(column_top_plate().translate((0, COL_Y, ztop)), name="column_top_plate", color=plate)
    A.add(C, name="lifting_column")
    Hd = cq.Assembly(name="head_with_arms")
    zc = ztop + TOP[2] + SIDE_H / 2                                             # arm base centre height
    for sx in (-1, 1):
        sp = shoulder_plate().rotate((0, 0, 0), (1, 0, 0), 90).rotate((0, 0, 0), (0, 0, 1), 90 * sx)
        Hd.add(sp.translate((sx * (HEAD_W / 2 - (SIDE_T if sx > 0 else 0)), COL_Y, zc)), name=f"shoulder_plate_{'right' if sx > 0 else 'left'}", color=plate)
        Hd.add(R.arm().rotate((0, 0, 0), (0, 1, 0), 90 * sx).translate((sx * HEAD_W / 2, COL_Y, zc)), name=f"piper_x_{'right' if sx > 0 else 'left'}_ENVELOPE", color=armc)
    Hd.add(R.tie_plate().translate((0, COL_Y, zc + SIDE_H / 2)), name="tie_plate_top", color=plate)
    A.add(Hd, name="head_with_arms")
    info = {"arm_base_height_low": zc - lift, "arm_base_height_high": zc - lift + COL_STROKE, "footprint_x_y": [CH_W + 2 * WHEEL_W + 10, CH_L],
            "deck_height": CH_CLEAR + CH_H + DECK_T, "height_retracted": zc - lift + SIDE_H / 2 + TIE_T,
            "height_extended": zc - lift + COL_STROKE + SIDE_H / 2 + TIE_T, "shoulders_apart": HEAD_W + 2 * R.J1_H,
            "arm_base_to_front_edge": CH_L / 2 - COL_Y}
    return A, info


def main():
    parts = {"column_foot_plate": column_foot_plate(), "column_top_plate": column_top_plate(), "shoulder_plate": shoulder_plate(),
             "tie_plate": R.tie_plate(), "deck_plate": deck_plate()}
    for n, p in parts.items():
        cq.exporters.export(p, str(OUT / "step_mobile" / f"{n}.step"))
    A, info = assembly()
    A.save(str(OUT / "step_mobile" / "assembly_mobile_piperx.step"))
    for nm, lf in (("retracted", 0.0), ("extended", COL_STROKE)):
        assembly(lf)[0].save(str(OUT / "step_mobile" / f"assembly_mobile_{nm}.step"))
    cq.exporters.export(A.toCompound(), str(OUT / "previews" / "assembly_mobile.stl"), tolerance=0.3)
    (OUT / "dimensions_mobile.json").write_text(json.dumps(info, indent=1, default=float))
    print(json.dumps(info, indent=1, default=float))


if __name__ == "__main__":
    main()
