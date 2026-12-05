# Skills for the one-camera robot (usb task)

Written by the keeper from drivers' notes and the scoring. One wrist camera (colour + depth). Each skill is marked
PROVEN (worked more than once and the scoring agreed), CHECKED (worked once) or UNPROVEN. No positions of things are
given here: they change every episode; measure them. Heights that follow from the known sizes in `task.json` are given.

Score so far: fable_01 done (10 commands), fable_02 done (23 commands: one over-push, then a re-seat), fable_03 done
(6 commands, following this file).

## The whole task (PROVEN: 3 of 3 truly done)

1. Start view: block and plug are both in the picture. `ray` at the block's top height (desk + 30 mm) on its four
   top corners and at the grip's top height (desk + 8 mm) on the grip's corners gives both to about 1 mm, the
   block's turn to 0.1 degree and the plug's turn.
2. Socket: look at the socket's face from in front and above (tool straight down, tool x = minus the face's
   outward normal, tool point 14 mm behind the face plane and 30 mm above the opening's middle). `depth` at five
   or more pixels along the face each side of the opening gives where the face is and how it is turned (2.7 and
   7.6 degrees so far; the opening has 0.25 mm of room a side over 10 mm, so match the turn). Both ends of the
   bright rim are visible in THIS view, but they are NOT symmetric (7.4 and 6.9 mm from the middle in fable_03):
   take the opening's middle from a `depth` row through the opening instead, using the readings at the FLOOR's
   height (desk + 12.4 mm), which run from wall to wall (12.5 mm). Something upright sits in the opening's upper
   half about 1.9 mm behind the face, 10.9 mm wide (a tongue): a row that lands on it reads too narrow. The
   opening's middle height is desk + 15 mm.
3. Plug: look from above with tool x along the plug toward its tip, tool point 36 mm beyond the grip's middle
   toward the tip, tool z = desk + 24 mm. `ray` at the grip's top height on the grip's two front corners; the
   grip's middle is 12.5 mm back from their midpoint.
4. Pick up: tool x from the cable toward the tip (camera on the cable's side). Over the grip's middle, down to
   tool z = desk + 6 mm, `grip_mm` 15 (jaws stop near 15.3 mm, finger push 31-33 N). Lift 20 mm.
5. Line up: straight-line move to 20 mm in front of the face: tool point = opening + 44.25 mm along the face's
   outward normal, PLUS 0.3 mm toward tool -y (the held plug sits 0.3 mm toward tool +y of the tool axis, both
   episodes), tool z = desk + 17 mm, tool x = minus the normal. The camera then sees the shell and the opening
   together between the fingers. Check: shell top by `depth` should be at tool z + 0.3 mm (the plug's centre line
   is 2.0 mm below the tool point). Sideways: take `depth` along one picture row through the opening (readings on
   its floor run from wall to wall, 12.5 mm) and along one row on the shell's top (12.0 mm); compare the two
   middles in millimetres, each at its own depth. Do NOT use the rim's ends here: a finger hides one of them.
6. Go in along tool +x in pieces, never more than is left: the tip meets the back wall when the tool point is
   14.05-14.4 mm in front of the face. No resistance is felt on the way (under 1 N). Start moves of 0.05-0.1 mm,
   each with `max_push_N` 3, at least 1.2 mm before the expected contact and let them run to 0.5 mm past it; the
   list stops at the first that reports the push. The whole insertion fits in one command.
7. Back off until the push is under 1 N, `grip_mm` 30, straight up 55 mm.

Steps 4-5 (grasp, lift, line-up pose) fit in one command, as do steps 6 and 7 each (fable_03 did the task in 6).
In the line-up picture the opening is seen upside down (floor in the upper rows, tongue and top lip below).

## Facts about the robot, the camera and the socket (CHECKED unless marked)

- With the tool straight down the camera is 108 mm toward tool -x, 104 mm up and 9 mm toward tool +y, looking 31
  degrees off the tool axis toward tool +x. Picture DOWN is tool +x, picture RIGHT is tool -y. The tool point shows
  at about v = 545.
- Tool point to the shell's tip, plug held by its grip's middle: 24.25-24.3 mm along tool x (PROVEN).
- `max_push_N` on a `d` move is checked in steps of about 2 mm of travel, whatever the speed. A move of 0.1 mm or
  less is checked at its end.
- THE BACK WALL IS NOT A HARD STOP ABOVE ABOUT 20 N. Near contact it is stiff (about 80 N/mm), but a 6 mm push with
  `max_push_N` 8 drove the plug 1.7 mm past home at 26 N; on release it sprang back by itself and rested at the
  wall. What counts is where the plug rests after release.
- The lead-in lips are tabs that stand about 1.4 mm in front of the block's face. With the plug home there is only
  about 0.5 mm between the grip's front and the lips.
- Closing the jaws on a plug already in the socket leaves 2-4 N sideways on the arm; 0.15-0.25 mm toward tool -y
  removes it.
- On release the plug settles about 0.1 mm outward and turns 1-2 degrees in the socket's play, then stays.

## Avoid

- Assuming the block is square to the desk.
- A long last push with `max_push_N` (see above).
- The rim's two ends as a measure when a finger is beside them.
- Checking "fully in" from behind and above: the top lip fills the gap. Use a side view (tool point 36 mm to one
  side of the plug along the face, tool x along the face, tool z = desk + 40 mm), or the plug's back end staying
  on the same picture rows.

## From the recipe's own runs (rc_201 to rc_206: all six DONE by the scoring, no teacher call)

- The method above runs as a program (`fable_lab/onecam/recipe_usb.py`): 13-15 commands, 5-6 minutes, 9.91-9.97 mm
  in, at most 0.15 mm to the side. (PROVEN, 6 episodes)
- From the first look the block can show two faces among the depth readings round the opening (rc_203: the socket's
  face nearly edge-on). For the rough first look take the upright plane that holds the most readings and passes the
  opening; measure the face properly from the close view. (CHECKED once)
