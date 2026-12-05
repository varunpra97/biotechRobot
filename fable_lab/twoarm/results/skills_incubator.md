# Skills for the two-arm robot: task incubator

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The incubator stands in a slightly different place every episode (up to 15 mm either way): MEASURE it; the positions
in `notes.md` are from single episodes and are only a guide to where to look.

Score so far: fable_01 DONE, 29 commands (outer door 87.7 degrees, knob 89.4, glass door 67.9). fable_02 DONE,
9 commands (87.8, 90.8, 68.3). Only arm L was used in both.

## The whole task in 8 move commands, as it worked in fable_02 (steps PROVEN unless marked)

1. Overview: arm L, `"q": [-1.5708, 0.8052, 0.8883, -0.083, 0, 0]` (gripper level, facing the bench's back), jaws 50.
   The incubator is behind arm L; handle and latch knob both show. (For arm L q1 = -1.5708 faces the back, +1.5708
   the front edge; for arm R the signs are the other way.)
2. Measure the handle bar's axis (a round vertical bar near the door's left edge) and the door's front face by depth.
   The door's hinge = bar axis - (-0.3157, -0.0722) in x, y: it is at the BACK plane of the door at its right edge,
   0.324 m from the bar. (A hinge guess 2 cm wrong made the bar slide 8 mm along the jaws in 20 degrees while the move
   reports looked normal.)
3. Grip the bar with a LEVEL gripper pointing from the arm's axis at the bar, jaws closing sideways, at z = 1.18
   (bench top 0.90), tool point 9-10 mm past the bar's axis (CHECKED at 7 mm: the bar then slips 2-3 mm toward the
   fingertips when the magnetic catch lets go, and one re-seat was needed), `grip_mm` 18 (the jaws stop at 22 mm,
   60 N). Pull along the arc about the hinge from the first millimetre (1, 2, 3 degrees at 0.004 m/s, then 3-degree
   steps at 0.01 m/s), the gripper always pointing from the arm's axis at the bar (the round bar turns in the jaws),
   to about 50 degrees. At z = 1.18 the level gripper has room all the way (17 degrees on the nearest joint at the
   end); at z = 1.15 it ran out near 35 degrees. Do not change the gripper's tilt while pulling.
4. Let go: jaws 50, then 30 mm BACK along the gripper's axis, then up. Not straight up: at 50 degrees the door-side
   finger lies under the handle's top standoff post.
5. Finish the outer door by PUSHING its inner face with the closed fingertips (jaws 0): gripper tilted 45 degrees
   down, rolled so the jaws close vertically, tool point at z = 1.21 (35 mm below the door's top); path = hinge +
   0.33 m along the door + 8 mm behind the door's plane, from 40 degrees in 3-4 degree steps to 88 at 0.008 m/s; come
   in along the line from the arm's axis from 90 mm short, already at path height (a 45-degree pose higher than
   320 mm above the bench has no solution), and get to that entry point by a move in the arm's own vertical plane
   (a level point on the entry line first, then down), not by a slanting move past a door's free edge. The door stays
   where it is left.
6. Knob: level gripper, jaws 30 on the way in (the door recess's left wall is 42 mm from the knob's centre), jaws
   closing sideways across the upright wing, finger ends 18 mm past the knob's front face, `grip_mm` 8;
   `turn_tool` [0, 0, -0.5236] three times and [0, 0, -0.2618] once: 105 degrees of gripper roll for the quarter
   turn (the knob lags the gripper by 10-20 degrees). The wing is level afterwards.
7. Glass door: jaws 30, `turn_tool` [0, 0, +0.2618] (the jaws now close vertically, camera on the left), 5 mm deeper
   (finger ends 23 mm past the knob's front face, 7 mm short of the glass), `grip_mm` 8 (jaws 16 on the hub). Pull
   along the arc about the glass door's hinge at 0.004 m/s to 55 degrees; hinge = knob front-face centre + (0.266,
   0.030); the door follows within 1 degree. Let go: jaws 30 and 40 mm along tool +x (sideways off the knob), then up.
8. Finish the glass door with the same push from behind: z = 1.15, 0.27 m along the door, 12 mm behind the glass's
   front plane, from 44 degrees in 2.5-degree steps to 64 at 0.006 m/s. It coasts 3-4 degrees past the fingertip.

## Measuring

- A door's angle: two depth points on its face at the same height, 0.1-0.25 m apart (repeatable to 1 degree).
- Depth on the glass seen at a grazing angle reads the glass's BACK face (6 mm behind): do not fit the glass hinge
  from such readings; use the knob.
- With the gripper tilted 30 degrees down the wrist camera looks onto the handle bar's top face between the fingers:
  the check of where the bar sits in the jaws.
- With the jaws closing vertically the gripper's body reaches 92 mm below the tool axis: mind the doors' tops (1.245).

## Things that do not work

- `both` with `"joints": true`: `both` is always two straight lines. `turn_tool` ignores `"speed"`.
- Lifting straight up off the handle after the pull (see 4). Backing straight out after letting go of the knob.

## Not tried by anyone

Arm R; pulling the outer door all the way by the handle; a different order.

## From the batch of 2026-11-26 (takeover b1_02, scored DONE: outer 88, knob 91, glass 54 degrees)

- The knob's height is NOT the same in every layout: here its axis was 1 mm lower (z 1.1094-1.1100) than the 1.1105
  carried over from earlier episodes. Jaws closed at the old height stopped at 14.0 mm (not about 16) with the tool
  point pushed 0.66 mm off its command: "closed off-centre", not a failure.
- Measure it: after the turn-back (jaws 30, knob between the fingers) take the top and bottom edges of the 16 mm part
  on a picture row that crosses it and close with the tool point at their middle. Good grip: 15.5-16.5 mm with the
  tool point within 0.2 mm of its command. Opening, lowering 0.9 mm and re-closing gave 15.96 mm.
- The 16 mm square part of the knob is only 12 mm deep, flush with the wing; it is not a hub running back to the
  glass (correction to the earlier notes).
- The pull by the knob alone brought the glass door to 54 degrees (45 needed); the push from behind was not needed.
