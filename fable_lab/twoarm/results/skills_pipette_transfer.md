# Skills for the two-arm robot: task pipette_transfer

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The bottles stand in slightly different places every episode (up to 12 mm either way): measure them. The
controller's stand does not move.

Score so far: fable_01 NOT COUNTED (cut off by a usage limit after the first half). fable_02 DONE, 12 commands:
exactly 5.0 ml moved from the media bottle into the empty bottle, nothing let out elsewhere, nothing touched.

## How to read the pipette (settled by the scoring)

fable_01 could not tell whether it had 4 or 5 ml: it had 5.0 ml (the scoring), exactly the pump's count. With the
tip well under the liquid, the pump's count IS what is in the pipette.
The rings were wrong that day and have been corrected since: there are now ten rings, one at every whole millilitre
from 1 to 10 counted from the tip's END (the tapered tip holds most of the first millilitre), thicker at 5 and 10.
5 ml now reaches the first thick ring.

## The first half as it worked in fable_01 (CHECKED): all by arm R; arm L only looks

1. Survey: both arms level at tool z 1.30, L at (-0.15, 0.42) looking +x, R at (0.15, 0.42) looking -x, camera on top.
   The stand, controller and both bottles are in the far corner on arm R's side. Directions below are given from arm
   R's axis as azimuth = angle from +y toward +x. Stand: azimuth 30 degrees, 0.35 m out. Bottles: about 0.59 m out,
   media near azimuth -6, empty near -30.
2. Take the controller: jaws 50; arm R level, pointing along azimuth 30, camera on top, to a pre-grasp 60 mm short;
   measure the handle (30 mm across, back face facing the arm); go in at 0.008 until the tool point is 18 mm beyond
   the handle's back face at z 1.195; `grip_mm` 27 (the jaws stop at 30 mm, 60 N). Pull level, straight back, 40 mm
   at 0.005: the stand lets go. Lift 0.09, then swing with `"joints": true`. The stand's post is in nobody's way.
3. Where the tip is, with that grip: 0.333 m from the tool point, 46.6 degrees below the tool's z axis in the arm's
   vertical plane (level tool: 0.229 m further out, 0.242 m lower), 1.7 mm to the left. Pitching the tool down by t
   degrees turns that offset with it; the pipette then leans 29.7 - t degrees from upright.
4. Pitch the tool 20-24 degrees below level for the bottles (30 is out of reach at their distance). Arm R's own camera
   NEVER sees the pipette (the controller's head hides it): arm L must watch. Before the first insertion hover the tip
   25-35 mm above the rim and check tip against mouth centre from two views of arm L with `tri` (single far depth
   readings of the tip were 3-5 mm off).
5. Go in and out ALONG THE PIPETTE'S OWN AXIS (never straight down with a leaning pipette), at 0.005: tip to 15 mm above
   the bench in the media bottle; `pump_ml` 5; wait 2 s; withdraw the same way. The bottle did not move.

## The second half as it worked in fable_02 (CHECKED)

6. To the empty bottle: NOT by joint 1 alone at the same pitch (the empty bottle was 10 mm further from arm R's axis than
   the media bottle, and pitch 24 had only 18 degrees of joint room there). A straight-line move to a hover over the
   empty bottle's mouth with the tool pitched 20 degrees below level (37 degrees of room) worked first time. With the
   tool pitched 20-24 degrees the tip sits 2-3 mm HIGHER than the 0.333 m / 46.6-degree numbers say (sideways place and
   lean are right).
7. Measure the empty bottle's mouth with arm L alone: depth, `ray` and two views with `tri` agreed within 1.5 mm. Arm L
   views that showed it: tool points (-0.1689, 0.7714, 1.25) and (-0.0657, 0.6541, 1.25), level (take them 20 degrees
   or more apart; these were 12.6).
8. Go 25 mm below the rim along the pipette's own axis, `pump_ml` 0, wait: the pipette is clear from tip to top and the
   bottle shows pink at its bottom. Withdraw along the axis. Arm R keeps the controller (the task does not ask for it
   to be put back).

Shorter: from the start pose reach the pre-grasp by turning joint 1 only (`q`) with the level tool 0.30 m out at z 1.30,
then straight down 105 mm (9 degrees of room on arrival); grasp, pull and lift can be one command; so can descent, pump
and wait; the far survey already gave both mouths within 2 mm.

## Things that do not work

- Looking at the controller straight on from arm R (the post hides it): roll the level gripper 90 degrees to look from the side.
- A level tool close to the arm's axis and high (0.17 m out, 0.42 m up) runs into a joint limit on a straight move.
- Depth reads the bottles' open mouths as flat discs: they are open all the same.
