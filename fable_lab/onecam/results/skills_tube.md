# Skills for the one-camera robot (tube task)

Written by the keeper from drivers' notes and the scoring. One wrist camera (colour + depth). Each skill is marked
PROVEN (worked more than once and the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The stand stands in a slightly different place and the rotor is turned differently every episode: measure them.
The centrifuge itself has stood in the same place in all three episodes so far (`notes.md` has the measured numbers).

Score so far: fable_01 NOT done (tube thrown off the bench by a fast joint swing during the carry). fable_02 DONE,
both halves, 34 commands: seated in the rotor 0.27 mm from fully down, back in the stand 0.27 mm from fully down.
fable_03 DONE, both halves, 19 commands: seated 0.29 mm from fully down; back in the stand 0.41 mm from fully down
but leaning 1.4 degrees (the scoring's number; the driver measured 2.4 on the cap's top), after a weak take-out grip.

## The whole round trip as it worked in fable_02 and fable_03 (PROVEN, except where a step says otherwise)

1. Look at the rotor from above (the overview posture q = [-1.0, 1.0864, 1.197, -0.896, 0, 0]). From depth: the
   hub's middle is the rotor's axis; the caps of seated tubes give the places' angles (every 15 degrees). Choose a
   free place on the far side from the arm (near 154 degrees seen from the axis) with BOTH neighbours free.
   If the far side is taken, a place 26 degrees off it worked (fable_03). A neighbour's cap is 14.7 mm away centre
   to centre: a finger would hit it, so never take a place beside an occupied one.
2. Rehearse with empty jaws: go to the pre-insert point for that place (50 mm back along the bore from the
   stand-grip seated point, gripper along the bore, closing tangentially, camera side up), advance 45 mm, come
   back, and run the carry path backwards to the stand. This finds poses the arm refuses before a tube is at stake.
   It costs no command: it fits in the one that takes the empty gripper from the rotor view to the stand.
3. Stand: look straight down from 70 mm above the cap. Do NOT use the very first picture for the cap: the tube was
   still settling (its tab end moved 2.7 mm afterwards). Cap top = the small level patch about 14 mm above the
   stand's top; tab line = its long axis. The depth patch's centre was 0.5 mm off: take the disc's middle from its
   edges in the colour picture, or correct after the look with the jaws at 14 mm.
4. Pick: gripper straight down, tool x along the tab line. Jaws 30, down to tool point 3 mm below the cap's top (last
   30 mm at 0.005 m/s), jaws 14, look (cap centred between the jaws? shift if not), jaws 11.4 (they stop at 11.5 mm,
   finger push 12 N). Lift 30 mm at 0.005 then 25 mm at 0.01.
5. Carry: three straight `to` moves, ONE per command, speed 0.02, tool z 1.165 over the housing: stand -> W1 (turning
   to the rotor orientation on the way) -> W2 -> pre-insert point (0.015). Finger push must stay the same.
6. Insert: from the pre-insert point the camera sees the bore's mouth and the tube's tip: correct sideways (0.7 mm
   toward tool +x was needed; it is built into the construction now). Measure both by depth in the tool's frame:
   the bore from a circle fitted to its far wall (readings 52-67 mm ahead), the held tube from a circle of its own
   radius fitted to its body 6-20 mm ahead. The held tube is NOT on the tool's axis: 0.3-0.4 mm toward tool -y in
   every grasp so far (the scoring agrees with the depth fit within 0.04 mm). Shift sideways by the difference
   (fable_03: +0.36 mm; fable_02 did not shift and it still went in).
   Forward along the tool axis 13 mm at 0.005, 16 mm at 0.004, 15.7 mm at 0.003 (44.7 in all: at 45 the finger ends
   are only 0.3-0.6 mm above the rotor's cone face). This is 5 mm SHORT of the stand-grip seated point. Open the jaws to 20: the
   tube slides the last 5 mm down by itself and seats. Do not try to drive it home with the jaws shut: a seated
   cap's top is only 4 mm above the cone face and the finger ends reach 8 mm below the cap's top.
7. Back 45 mm at 0.005; check seating (the cap top's place along the bore against the other seated caps); go to W2
   (more than 60 mm clear).
8. Take it out (CHECKED once; went wrong once): back to the pre-insert point ON THE BORE'S LINE (take out any
   sideways shift made for the held tube), forward 35 mm at 0.01 and 10 mm at 0.003 (tool point 1.7 mm ABOVE the
   cap's top), jaws 14. Look: the cap's top by depth, across the closing direction; move so it is within 0.15 mm
   of the middle. Jaws 11.4 as a command of its own and READ THE PUSH before pulling: expect 11.5 mm and 11 N (they
   hold the lid plate and the top of the rim). fable_03 closed 0.43 mm off-centre, 0.3 mm less deep (44.7 mm), and
   pulled in the same command: 11.43 mm and only 2.8 N, the tube turned 15-20 degrees and tilted 1.4 in the jaws.
   Which of off-centre and less deep did it is not known. If the push is weak: open to 14, look, centre, close again.
   Back 12 mm at 0.003, 33 mm at 0.005. The tube's tip is now 40.6 mm beyond the tool point (35.9 with the stand grip).
9. Carry back: W2 -> W1 -> 57 mm above the stand's hole at the pick's x, y and orientation, speed 0.02.
10. Into the stand: down 25 mm at 0.005, 15 mm at 0.004, then to tool z = (cap top before the pick) + 1.7 mm +
    0.5 mm at 0.003. Jaws 25. Up 70 mm. Check: cap top's height as before the pick.
    The hole is not exactly where the cap's middle was before the pick (0.5 mm off in fable_03: the tube leans in the
    loose hole). With a squarely held tube the pick's x, y worked (fable_02). A tube that is tilted in the jaws
    stays leaning after the release: better to regrasp squarely at the rotor than to carry a tilted tube.

## Carry: what not to do (from fable_01's loss)

- The centrifuge's lid stands OPEN, nearly upright, behind the bowl, to well above carrying height.
- With a tube in the jaws never use `{"q": ...}` or `"joints": true` moves: they are fast and ignore `"speed"`.
- Tilted 45 degrees at z 1.165 the arm stops (joint 4) nearer than about 0.28 m from its axis.

## Facts about the robot and camera (CHECKED)

- The tool point shows at about pixel (682, 544); the tool axis runs up the picture from there. Picture-down is
  tool +x. The lens is 9 mm to the tool's +y side.
- The simulator runs 5-10 times slower than the clock: give each send a wait of several minutes. If a send prints
  "no reply within 900 s" the command is still running: wait for its out file, do not send again.
- The jaws give about 93 N of push per mm between where they stop and the width commanded.
- "tool_axes_columns" has the tool's axes as columns: tool coordinates of a point X are (X - tool_point) @ M.
- With the jaws at 14 round the cap, "the left gap looks bigger than the right" in the colour picture is perspective
  (the lens is 9 mm to one side): measure the cap by depth instead.
- Going back to exactly the same joint angles and subtracting the two colour pictures shows only what changed.

## Not tried by anyone

A place with an occupied neighbour (geometry says a finger would hit the neighbour's cap); gripping tighter than
11.4; faster carries; straightening a tube that leans in the stand.

## From the recipe's own runs (rc_201 to rc_204: all four DONE by the scoring)

- The whole method above now runs as a program (`fable_lab/onecam/recipe_tube.py`): 22-24 commands, 15-17 minutes.
- How the rotor is turned comes from depth alone, given the hub's middle: round the ring of bores a mouth is a hole and
  a cap a bump; the turn of a 15-degree comb that fits them best is the places' angle (within about 0.2 degrees of
  the scoring on 55 pictures when the ring is seen clearly). No bore has to be pointed out. (PROVEN, 4 episodes)
- The held tube's TIP by depth (a line through four circle fits along the body, carried on to the tip): the tip is
  0.8-1.3 mm from where it was in the jaws after the pick once the tube has been to the rotor and back. Shift the
  tool by that difference before lowering into the stand (rc_203, rc_204: cap back within 0.3-0.8 mm of its
  place; without it rc_202's tube went in tilted 3.8 degrees and slid in the jaws). (CHECKED twice)
- If the push falls while lowering into the stand, read the cap's top by depth: within 2 mm of its height before the
  pick means the tube is in the hole; open the jaws and it drops home (the teacher did exactly this in rc_202). (CHECKED once, by the teacher)
- Take-out with the jaws centred on the seated cap and 45.0 mm advance gave 9.7-10.6 N at closing, 10.0-11.9 N after
  the pull, four times out of four. (PROVEN)
- The stand's empty hole after the pick is 5 px from where the cap's middle was (four teacher answers).

## From the second round of recipe runs (rc_205 to rc_211: all seven DONE; three needed the teacher or a program change)

- Let EVERY tube go above the bottom of the stand's hole: 4 mm short of the lowering height, 5 mm if its tip is more
  than 0.7 mm off across the jaws. It drops home. (PROVEN: rc_208 to rc_211, the teacher in rc_207, fable_03.)
  Driving a leaning tube to the bottom with the jaws shut levers the lid off its latch (rc_206: lid sprang open).
- An open lid can be closed with the shut jaws as a probe: touch the tab end, carry it along its arc over the hinge,
  push it over the mouth, press down at the tube's centre to 0.2 mm above the old cap-top height (the teacher,
  rc_206, commands 22-27 in its takeover notes; the scoring found the lid latched). (CHECKED once)
- Take-out grip: usual 10.5 N at 11.52 mm. Sometimes light (7.5 N in rc_207, 2.4 N in rc_208); WHY is not known.
  A tube held at 4-7 N is still held squarely and can be carried home (rc_207 at 6.7 N, rc_208 at 4.4 N): check the
  pose by depth (tip within 1.5 mm of the tool's axis) instead of stopping on the push alone. Closing further raises
  the push only a little (11.20 commanded: jaws 11.25, 4.4 N). (CHECKED twice; the weakest step)
- The small model (second round) finds the stand's empty hole after the pick; it never learned the empty rotor bore.
