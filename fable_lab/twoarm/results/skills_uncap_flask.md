# Skills for the two-arm robot: task uncap_flask

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The flask lies in a slightly different place and is turned a few degrees differently every episode: measure it.

Score so far: fable_01 DONE, 10 commands: cap turned 360 degrees and off its thread, taken 80 mm clear, nothing
spilled, the flask held level in arm L's gripper 250 mm above the bench. fable_02 DONE the same way, 9 commands, on
a flask turned -3.75 degrees about the vertical and lying 10 mm further into the bench.

## The whole task as it worked in fable_01 and fable_02 (PROVEN)

0. The flask is TURNED a few degrees about the vertical: measure the turn t. Scan `depth` pixel by pixel across the
   body's top face on two rows about 50 mm apart and take the mid-points (good to 0.3 degrees); the cap's mid-point
   lies on the same line. Lay everything out along that axis: body centre = bottom-end centre + 31 mm, cap end-face
   centre = bottom-end centre + 100 mm along it (x, y), 19.5 mm above the bench. For both arms use
   rot = Rz(t) x the rot given below, and put arm R's stand-off and approach points on the turned neck axis
   (cos15 cos t, cos15 sin t, sin15). Both arms accepted that at -3.75 degrees (larger turns: not tried).

1. Look from straight above with both cameras: both arms keep their 30-degree outward tilt, L's tool point to about
   x -0.15, R's to about x 0.08, on the line between the arms, z 1.06. The flask lies along that line, cap toward
   arm R. With `depth` measure the body's edges, its middle across (y), and the cap's top line. Depth reads the
   flask's top face and the cap well from above. The cap's end-face centre = the top edge of the end face + 12 mm
   down the face.
2. Holder = the arm at the flask's bottom end (L). Keep its 30-degree outward tilt, jaws closing across the flask's
   50 mm width, tool point over the middle of the body; jaws 64, straight down at 0.008 to 10 mm above the bench
   (finger ends about 6 mm above it), jaws 49: they stop at 50 mm with 60 N. The flask does not shift.
3. Lift straight up: 20 mm at 0.005, then to 250 mm above where it lay at 0.02. The flask stays as it lay (neck 15
   degrees up, medium stays in). The holder's least room on a joint there was 10 degrees: it held.
4. Other arm (R): tilted 75 degrees outward (15 degrees below level), which is along the neck's axis: for R
   `"rot": [[0.2588,0,-0.9659],[0,-1,0],[-0.9659,0,-0.2588]]`. Stand 100 mm out on the neck's axis; from there its
   camera sees the cap's end face and mark; re-measure the cap's end-face centre (it was exactly where it lay + the
   lift). Jaws 36, go in at 0.004 until the tool point is 8 mm past the end face (finger ends 13 mm in), jaws 23:
   they stop at 23.6 mm with 49-56 N.
5. Unscrew = `turn_tool` about z, NEGATIVE for arm R (its joint 6 rises), in pieces of at most 1.5 rad up to joint 6 =
   3.0; open to 36; send `q` with only joint 6 changed to -3.0; close to 23; turn on to 7 rad in all (1.1 turns).
   The cap's mark keeps its angle in R's picture while gripped (no slip). The thread gives no travel along the axis
   and no force: after a full turn the cap is simply free. With a turned rot joint 6 does not start at exactly 0;
   build the re-grip `q` from the joints in the reply to the first turns (joints 1-5 differ from the stand-off's).
6. Test: 4 mm back along the tool axis at 0.002: the cap follows, the pushes do not change. Then 76 mm more at
   0.004-0.015. Both arms keep hold (flask in L, cap in R).

The eight move commands: look from above; L grip; R clear + lift + R to stand-off; R in + grip; first 3 rad;
re-grip + 4 rad; 4 mm test pull; pull out. Keep the test pull separate: if the cap were not free a long pull would
drag the flask out of L's fingers.

## Shorter ways suggested by the drivers, not tried

- Pre-roll R to joint 6 = -3.0 before the first grip: about 6 rad in one grip.
- Lift the flask only 200 mm: more room on the holder's joints.

## Not tried by anyone

Holding with R and unscrewing with L; a flask turned the other way round; putting flask or cap down afterwards.
