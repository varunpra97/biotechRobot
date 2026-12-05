# Two PiPER-X arms on a lifting column on a floor rail (design draft, 2026-11-11)

First draft for building the scene-2 robot for real with AgileX PiPER-X arms in place of the Fairino FR5:
two arms on the opposite sides of one height-adjustable head, on a mast that travels along a rail on the floor in
front of the bench. Nothing here has been built or simulated; the catalogue dimensions must be checked against the
parts actually bought before any plate is machined.

## Layout (X along the rail, Y towards the bench, Z up; mm)

| Assembly | What it is | Key numbers |
|---|---|---|
| Common base | frame of two 4080 beams on five 4040 cross beams, on ten levelling feet anchored to the floor | 1600 x 380 footprint, 80 high |
| Floor rail (X) | two HGR20 rails 300 apart, four HGH20CA blocks, SFU1610 ball screw, NEMA 23 closed-loop stepper | travel 1100 |
| Carriage | 15 mm aluminium plate on the four blocks; the mast bolts to it with three corner brackets | 400 x 380, top at 125 above the floor |
| Vertical assembly (Z) | 80 x 160 extrusion mast, two HGR15 rails on riser bars, four HGH15CA blocks, SFU1605 ball screw, NEMA 23 stepper with brake on top | mast 1450 long, lift 700, top of the robot at about 1655 |
| Head | Z carriage plate + two shoulder plates + two tie plates, a box 220 wide | arm bases on the outer faces, joint-1 axes pointing left and right |
| Arms | two PiPER-X, side-mounted, facing away from each other | base centres 220 apart; shoulders 466 apart; height 675 to 1375 above the floor |

The arm bases are 130 in front of the rail centre line. With the frame's front edge 100 from the bench, the arm
bases stand about 160 short of the bench edge, and their height runs from 225 below to 475 above a 900 mm bench.

## Files

- `build_robot.py`: the parametric model (CadQuery). Change the numbers at the top and run it again.
- `step/assembly_piperx_dual_arm.step`: the whole robot (mid lift, mid rail). `assembly_pose_*.step`: both ends.
- `step/x_carriage_plate.step`, `z_carriage_plate.step`, `shoulder_plate.step`, `tie_plate.step`,
  `screw_riser.step`, `rail_riser.step`: the six parts to machine (10 pieces in all). STL copies beside them.
- `BOM.csv`: everything to buy, with rough prices. `previews/`: pictures. `dimensions.json`: the numbers above.

## What the arm data rests on

| Fact | Value | Source |
|---|---|---|
| Price, reach, payload, repeatability | USD 4,250; 669 mm; 1.5 kg; +-0.1 mm | usrobotstore.com/products/piper-x (read 2026-11-11) |
| Weight | 4.5 kg | AgileX product page as quoted by search results; not read directly |
| Base | 70 x 70 mm, 4 x M5 | retailer tables and the PiPER (not X) manual; CONFIRM for the X |
| Joint offsets | shoulder 123 above the base; links 285, 273, 77, 35; gripper 135 | AgileX `piper_x_description.urdf` (GitHub, piper_isaac_sim) |

The arms in the STEP files are envelopes drawn from those offsets, not AgileX's CAD. AgileX publishes meshes in
`github.com/agilexrobotics/piper_isaac_sim` (`piper_x_description`); a STEP file was not found.

## Open points before buying

1. **Lid force against a 1.5 kg payload.** Closing a snap-cap lid takes 35 to 80 N and opening 18 to 33 N
   (DESIGN.md of scene 2). 1.5 kg is about 15 N of rated load. The FR5 this replaces carries 5 kg. Either the lid
   is closed by a fixed press on the bench, or the arm's real push force near its base has to be measured first.
2. **Reach.** 669 mm against the FR5's 922 mm. The rail and lift make up for it along the bench and in height, not
   in depth: about 500 mm into the bench from its front edge is the practical limit. Not yet checked in simulation.
3. **Side mounting.** The design bolts the bases to vertical plates. The PiPER software has installation settings
   for side mounting; that this holds for the PiPER-X, and at full payload, is not confirmed.
4. **Catalogue dimensions.** Block bolt patterns, block heights and screw-support heights are the usual
   HIWIN-pattern values. Brands differ by a millimetre or two; the Z nut housing will need a shim.
5. **Accuracy.** A stepper-driven ball screw repeats to a few hundredths of a millimetre, but the mast is 1.4 m
   tall on a 380 mm wide base: expect a few tenths of sway at the head when the rail accelerates. Move the rail
   slowly or let it settle before fine work.
6. **Safety.** Brake on the Z motor (in the BOM), limit switches on both axes, an emergency stop that cuts the
   steppers and the arms, and the frame anchored to the floor.

Rough cost from BOM.csv: about USD 8,700 for the two arms and USD 2,300 to 2,800 for everything else.
