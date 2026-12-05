# Skills for the two-arm robot: task tilt_flask

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The flask lies in a slightly different place and is turned a few degrees differently every episode; the controller's
stand does not move.

Score so far: fable_01 DONE, 19 commands: 4.63 ml of the 5 ml in the pipette, 0.37 ml left in the flask, nothing
spilled, the pipette touched nothing.

## The whole task as it worked in fable_01 (CHECKED)

1. Arm R takes the controller (see below). Its first approach must be 0.30 m out from its axis at z 1.195 (0.27 m is out
   of reach). Pull in to 0.25 m out and z 1.35 before swinging: a bottle about 110 mm tall stands under the path.
2. Measure the pipette BEFORE touching the flask: arm R at tool point [0.0897, 0.42, 1.3047] pitched 2 degrees below
   level; arm L (30-degree tilt, camera straight down) at tool point [-0.1315, 0.42, 1.15] sees the pipette: check the
   tip and the lean with depth along the body. The pipette leans 30.0 degrees minus arm R's downward pitch from
   upright, so the flask must be tilted at least about 52.5 degrees neck-up for the pipette to lie along its neck.
   Park arm R at x 0.248, z 1.375.
3. Arm L takes the flask STRAIGHT DOWN over the middle of its body (not the 30-degree hold of the cap task, which
   cannot reach the tilt needed): tool point 10 mm above the bench, jaws 64 then 49; lift to z 0.97; then ONE slow move
   (0.008 m/s) to tool point about [-0.12, y, 1.04] tilted 54.24 degrees outward: the flask turns neck-up with the
   gripper and the medium runs to the base end. The mouth stays up throughout.
4. The jaws do not square the flask (it stayed turned 1.4 degrees, the mouth 1.5 mm off arm L's line): after tilting,
   measure the mouth disc's centre by depth (far and near edge, left and right edge) and set arm R's sideways position
   from that. The mouth's centre is about 1 mm higher than the catalogue sizes give, and the mouth's plane is 17.7 mm
   along the neck, not 20.
5. Bring the pipette in ALONG ITS OWN AXIS through the middle of the neck in two or three stops (0.004-0.005 m/s),
   checking by depth at the mouth each time. Aim the tip's end at about 3 mm from the base's outer face and 4 mm above
   the outer bottom face, arm R pitched about 2.1 degrees. Clearances were about 1.7-2 mm in the neck and 1.3 mm from
   the walls at the tip.
6. `pump_ml` 9 once (the pump counts air too; what matters is what the rings show): read the level against rings 4 and
   5 in arm L's picture (ring 4 is about 12 mm outside the mouth when the tip is in the corner). With the tip 5-6 mm
   from the corner only 2.95 ml came up; 3.3 mm lower brought the rest.
7. Withdraw along the same axis (125 mm at 0.004); arm R back 0.10 in x; arm L lays the flask down the way it came.

Seeing: an empty pipette is invisible inside the frosted flask, and the mouth looks closed though the pipette passes
through; the dark shape in the pool is about 30 px beyond the true tip. Long commands take over three minutes: wait
for the `out_NNNN.json` file.

## The flask (from the cap task; PROVEN twice)

- It lies on the line between the arms, neck toward arm R. Look from straight above with both cameras (both arms at
  their 30-degree outward tilt, L's tool point at about x -0.15, R's at about x 0.08, z 1.06) and measure the body's
  edges, its middle across (y) and the neck with `depth`. Depth reads the flask's top face well from above.
- Arm L holds it: 30-degree outward tilt kept, jaws closing across the flask's 50 mm width, tool point over the middle
  of the body; jaws 64, straight down at 0.008 to 10 mm above the bench, jaws 49 (they stop at 50 mm with 60 N). The
  flask does not shift, and it stays level when lifted straight up (20 mm at 0.005, then faster): the neck keeps
  rising 15 degrees. Lifted 250 mm, arm L had 10 degrees of room on its nearest joint.
- The flask turns with the gripper that holds it: tilting arm L's gripper tilts the flask by the same angle. Remember
  what an arm can and cannot do (task.json): it cannot tilt its gripper inward, and straight down it reaches only
  0.17-0.32 m from its axis at 130 mm above the bench and nowhere higher.

## The controller and pipette (from the bottle task; CHECKED once)

- The stand is behind arm R: from arm R's axis, 0.35 m out in the direction 30 degrees from +y toward +x. Only arm R
  reaches it. The handle hangs on arm R's side, the nose and pipette point away from arm R and down.
- Take it: jaws 50; arm R level, pointing along that direction, camera on top, to a pre-grasp 60 mm short; measure the
  handle (30 mm across; its back face faces the arm); go in at 0.008 until the tool point is 18 mm beyond the handle's
  back face at z 1.195; `grip_mm` 27 (the jaws stop at 30 mm, 60 N). Pull level, straight back, 40 mm at 0.005: the
  stand lets go. Lift 0.09, then swing with `"joints": true`.
- Where the tip is with that grip: 0.333 m from the tool point, 46.6 degrees below the tool's z axis in the arm's
  vertical plane (level tool: 0.229 m further out, 0.242 m lower), 1.7 mm to the left. Pitching the tool down by t
  degrees turns that offset with it; the pipette then leans 29.7 - t degrees from upright (pitching the tool UP makes
  it lean more).
- Arm R's own camera NEVER sees the pipette (the controller's head hides it): arm L's camera must watch the tip. Single
  far depth readings of the tip were 3-5 mm off: check the tip against its target from two views with `tri`.
- Move the pipette in and out of an opening ALONG ITS OWN AXIS.
- The pump: with the tip well under the liquid, `pump_ml` v puts exactly v ml in the pipette (the scoring). It cannot
  tell liquid from air: if the tip is not in the liquid it counts all the same. The pipette has ten rings, one at
  every whole millilitre from 1 to 10 counted from the tip's END, thicker at 5 and 10.
- Reach while holding the controller: tool pitched 15 degrees below level at 0.42 m out and 0.43 m up: plenty of room;
  24 degrees at 0.48 m out, 0.46 m up: 12 degrees of room; 30 degrees there: out of reach. A level tool close to the
  axis and high (0.17 m out, 0.42 m up) runs into a joint limit.

## Not tried by anyone

A flask turned more than a few degrees; drawing in one go with the tip at the final spot from the start.

## Found by the recipe's live runs (local_01 to local_03, 2026-11-26)

- THE CAMERA STICKS OUT. With arm L's gripper straight down, its camera stands 108 mm toward arm R and 104 mm above
  the tool point: right under the parked pipette's tip (z 1.123). At tool z 0.97 the housing passed the tip by about
  2 cm in fable_01 and brushed it in local_02 (flask 11 mm nearer arm R), which pushed the pipette in the nose and
  spoiled the episode. Carry and square the flask at tool z 0.95 (CHECKED in local_03). The scoring now fails an
  episode in which any part of the robot touches the pipette.
- The handle's back face LEANS (about 0.08 mm further out per mm of height). Measure it where the jaws will close, or
  allow for the lean: a face measured 20 mm lower put the whole pipette 1.4-1.6 mm off (local_01; Fable finished it by
  shifting arm R 1.6 mm). With the lean allowed for, the pipette sat within 0.1 mm of fable_01's (local_02, local_03).
- Measure the pipette in the grip before touching the flask, and USE the number: fit a 4.8 mm-radius rod to arm L's
  depth readings 60-190 mm up from the tip (residual 0.05 mm) and shift arm R's targets by the offset. PROVEN.
- A flask lying turned (-4.5 and -5.1 degrees tried): take it straight down with the jaws turned to it, lift, turn the
  wrist back while moving onto the line between the arms. The mouth then stands within 0.2 mm of where the grip puts
  it. PROVEN twice.
- One `pump_ml` 9 with the tip at s 3, h 4 brings up 4.4-4.6 ml. PROVEN three times.
- Reading the pink column from arm L's colour picture comes out about 0.3 ml low (4.13 read, 4.43 true).

## From the batch of 2026-11-26 (takeovers b1_02 and b1_05)

- b1_02, scored NOT done although the teacher drew 4.47 ml cleanly: the pipette had been touched by arm L before the
  teacher was called, and a touched pipette fails the task whatever happens afterwards. What it looked like in the
  pictures: the pipette measured on its line in arm R's grip (0.05 mm), then 1.2-1.3 mm off at the first stop outside
  the mouth, and arm R's own depth picture of the controller's head jumped 0.3 mm exactly at the command in which
  arm L went down for the flask (the recipe's command 6) and did not move again. The flask lay near arm R
  (grip x about -0.08): arm L's camera passes the parked tip by about 28 mm at the lens, less at the housing.
- So, when taking over at "the pipette is not on its line outside the mouth": FIRST compare arm R's depth of the
  controller's head, fixed pixels, in the pictures before and after each earlier command. A jump at the command where
  arm L came down for the flask means arm L knocked the pipette: the episode is lost. Say so in the notes, send quit,
  and do not spend the episode's remaining commands. No jump (a grip that sat off from the start): correct arm R
  sideways onto the measured line and go on, as local_01's and b1_02's teachers did.
- For the driver who has the whole episode: with the flask near arm R, do not bring arm L straight down beside the
  parked pipette. Back off in x first (to about -0.20), turn there and come in low (tool z 0.95), or swing arm R
  aside before arm L moves.
- b1_05, scored DONE (4.37 ml): the recipe's reading of the pink column said 3.7 ml and called the teacher for
  nothing. The reading stopped at the dark line of ring 4 (98 mm from the tip); the medium went on to 113 mm. Read the
  column against the bare bench (swing arm R 6 degrees about its axis if the pipette lies over the pink flask in arm
  L's picture), bridge the ring lines, and scan in 1-2 mm steps. 113 mm of column = 4.4 ml.
