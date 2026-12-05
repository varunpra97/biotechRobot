# Skills for the two-arm robot: task attach_pipette

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The rack stands in a slightly different place every episode (up to 8 mm either way); the controller's stand does not move.

Score so far: fable_01 DONE, 23 commands: end piece off, pipette seated 10.6 mm deep in the nose, sleeve off, and
no gripper touched the bare pipette. Two things in it were not clean and are corrected below (the full-force grips).

What the scoring counts as "touching the bare pipette": a gripper (or anything but the wrapper and the controller's
nose) touching a part of the pipette that is NOT under the sleeve or the end piece at that moment. Holding the
pipette through its wrapper is the right way to hold it and does not count.

## The whole task as it worked in fable_01 (CHECKED, except where marked)

1. Looks: arm L level at about (-0.28, 0.42, 1.30) (its camera then looks 30 degrees down toward +x) shows the whole
   bench, the rack on the line between the arms, and the controller's stand behind arm R. The wrapped pipette leans
   30 degrees from upright in the x-z plane, top toward arm R; the clip holds its sleeve low down.
2. GRIP PAPER BY WIDTH, NEVER WITH A SMALL `grip_mm`. The sleeve is 14 mm across and springy: at `grip_mm` 10.5 the
   jaws stop at 10.1-10.7 mm with 10-20 N; that holds the sleeve and the pipette's weight, carries it, takes the
   nose's push and pulls the sleeve off. `grip_mm` 8 goes straight through the paper onto the pipette inside with
   60 N (fable_01 did that for three commands; not a bare touch, but not how to hold it).
3. End piece (UNPROVEN as written): its lip is a flat plate 1.5 mm thick, 20 mm wide, 13 mm tall, standing on the
   wrapper's end. Close on the lip to a width just under its thickness, NOT 0, and pull along the pipette's axis
   away from it (direction (0.5, 0, 0.866) for a 30-degree lean toward +x). In fable_01 arm R closed with `grip_mm` 0
   and the end piece shot off sideways and landed 0.47 m away; it counted as off, and the mouthpiece end was not
   touched, but that is not a way to rely on.
4. Hold and take out of the rack: arm L level from -x on the sleeve 25-30 mm below the sleeve's top edge (the grip
   from which arm L's own camera sees the mouthpiece end, 74 mm up the pipette, and later the nose coming onto it);
   arm R level from +x on the sleeve 33 mm lower; both at `grip_mm` 10.5; then both `d` (0, -0.04, 0) at 0.004 m/s:
   the clip lets go. Arm R opens and backs off 0.10 in +x. Arm L alone carries the pipette (no slip at 10 N).
5. Carry the pipette, before fetching the controller, to arm L's tool point about (0.09, 0.42, 1.365), level, the
   pipette still leaning 30 degrees toward arm R. Height matters: the sleeve must later travel about 285 mm down the
   pipette's axis, so the mouthpiece end has to be at z 1.43 or higher or the sleeve's lower end reaches the bench.
6. Controller: arm R level, pointing along the direction 59.9 degrees from +x (from its own axis at the stand), jaws
   50, to a pre-grasp, then forward at 0.005 until the tool point is 18 mm beyond the handle's back face at z 1.15;
   `grip_mm` 26 (the jaws stop at 30 mm, 60 N); pull back level 40 mm at 0.004: the stand lets go. Up and back, then
   `"joints": true` to (0.30, 0.42, 1.385) with the gripper pointing along -x, then straight to about (0.21, 0.42, 1.385).
   The nose is a FUNNEL, 25-26 mm across at its opening. With that grip the centre of the nose's rim is 84.5 mm
   forward of arm R's tool point and 65.5 mm above it; an estimate from a far view was 9 mm out: measure it close.
7. Mate, watched by arm L's camera (arm R's cannot see its own nose): put the rim's centre on the pipette's axis line
   a few millimetres above the mouthpiece end, look again, then push along the pipette's axis at 0.002 m/s until the
   nose is about 15 mm past the end (it seated at 10.6 mm depth). The pipette first slides about 3 mm down inside
   the sleeve. Test: lift arm R 4 mm back up the axis; the pipette comes up with the nose, the sleeve's edge stays.
8. Sleeve off: arm L, still at `grip_mm` 10.5, moves 285 mm down the pipette's axis at 0.01 m/s (for the 30-degree lean:
   `d` (-0.1425, 0, -0.2468)); keep the sleeve's lower end clear of the rack. Then arm L swings away and drops it.

## Reach facts found here

- Arm R close to its own axis (nearer than about 0.21 m) must be exactly in its own plane (y 0.42): 1.9 mm off, a move
  was refused (a wrist singularity). Correct a sideways error with arm L instead.
- An arm can point a few degrees sideways after all: 4-6 degrees worked at 0.37-0.55 m from its axis; 28 degrees at
  0.215 m was refused.
- Arm R level reached (0.12, 0.42, 1.38). Level at z 1.15 it goes in only to 0.318 m from its axis.
- A straight move of 0.2-0.3 m at 0.01 m/s takes 2-4 minutes of clock time.

## Not tried by anyone

Tearing the end piece off by a pull; taking the pipette out of the rack with one light grip; a sleeve pull shared
between the two arms.

## Found by the recipe's live runs (local_01 to local_04, 2026-11-26)

- THE CONTROLLER SITS DIFFERENTLY IN ARM R'S JAWS EVERY TIME: its nose leaned 25.8, 27.5, 27.9 and 29.0 degrees from
  straight down in four grips, and stood 2-3 mm to one side. The mouthpiece must enter within 1.5 mm of the nose's
  axis, so placing the nose from arm R's joints alone fails (local_01: 3 mm off, never seated, and the sleeve pull then
  took the pipette down with the sleeve). MEASURE THE NOSE each time with arm L's camera from the hold: fit a cone
  (13 mm radius at the opening, narrowing 0.13 mm per mm going back) to the depth readings on its outside, and take its
  place ALONG its axis from where the readings end (the opening); the taper alone lets the fit slide 7 mm along
  the axis. Good to 0.1 mm and 0.1 degree. PROVEN (local_02, local_04: seated 0.3 mm off the axis).
- Line up before pushing: arm L turns the pipette to the nose's lean (2.1 degrees above its level hold worked, pivoting
  about its tool point; re-measure the mouthpiece end afterwards) and takes out the sideways error; arm R moves in its
  own plane only, puts the opening 5 mm above the mouthpiece end and pushes 20 mm ALONG THE NOSE'S OWN AXIS at
  0.002 m/s. Then pull the sleeve along that same axis.
- The paper's push at a given width varies a lot (4 to 21 N at 10.5-10.7 mm). A light reading is not a lost grip:
  close to 10.2, then 10.0 mm (the pipette inside is 9.6). At 10.0-10.3 mm it read 6-10 N and held through carry, push
  and sleeve pull. PROVEN three times.
- The rack stood up to 15 mm from where it stood in fable_01 (fable_01's own stood near one end of its range). The
  wrapped pipette in the rack is measured as a 14 mm rod leaning 30 degrees (fit residual 0.2 mm).
- The end piece came off every time with arm L closed to 8 mm and arm R closed fully on the lip (four times). The
  gentler way (grip the lip just under its thickness and pull along the axis) is still untried.
- Final check that works: after the sleeve is dropped, arm L level at (-0.2, 0.42, 1.30) sees the pipette below the
  nose; a rod on the nose's axis that measures 9.5-9.7 mm across (a wrapped one measures 13.8) is a bare pipette.

## From the batch of 2026-11-26 (takeover b1_06)

- The sleeve pull can lose the sleeve part-way: in b1_06 the controller turned 5 degrees nose-down in arm R's jaws
  during the 285 mm pull (lean 29.3 -> 24.4 degrees), the pipette swung toward arm L's fingertips and the sleeve
  slid out past them after 86 mm. Arm L finished its move empty (finger push 0.0 N) and "dropped" nothing.
- After the pull and before the drop: read arm L's finger push. 0 N at the commanded width = empty jaws = the sleeve
  is still on the pipette. Go back for it.
- What worked (takeover, 7 commands from the first look to sleeve off): hold the sleeve with the pipette about
  11 mm behind the tool point (not at it), `grip_mm` 10.0 (about 9 N); pull along the pipette's axis as measured NOW,
  in stages (30, 60, 80, rest) at 0.004 m/s; after each stage check that the sleeve's top edge has not moved in arm
  L's picture, the rings are where they were, and the lean has not changed. The controller did not turn at all.
  (Slower pull and deeper hold were changed together: which one mattered is not known.)
- Budget the height before pulling: the sleeve's lower end finishes (332 + 280) mm x cos(lean) below the mouthpiece
  end. Raise arm R first if that comes within 30 mm of the bench (it was raised 60 mm here).
