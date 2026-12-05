# Skills for the two-arm robot: task open_tube

Written by the keeper from drivers' notes and the scoring. Each skill is marked PROVEN (worked more than once and
the scoring agreed), CHECKED (worked once and the scoring agreed) or UNPROVEN.
The stand stands in a slightly different place every episode (up to 12 mm either way): measure it.

Score so far: fable_04 DONE (19 commands): lid open 120 degrees, tube never more than 1.2 mm from its seat (the scoring).
fable_03 NOT done (8 commands): a new hold, arm L pinching the tube's bare body under the rim, held the tube
still up to 9 N; then one big tightening step threw the tube out of the stand. The lid and tab were never touched.
fable_02 NOT COUNTED (cut off by a usage limit after 26 commands, lid still shut, tube in its stand).
fable_01 NOT done. The lid did unsnap and stay open, but the tube came out of its stand with it (the
scoring: 35 mm from its seat at that moment, later 180 mm); the driver put it back in 17 commands. The task asks that
the tube STAYS in its stand: the scoring fails an episode in which the tube is ever more than 6 mm from its seat.

## The whole task as it worked in fable_04 (CHECKED by the scoring)

Everything is given from the lid's centre C (measure it from straight above: arm L at its 30-degree tilt, tool point
C + (-39.9, -8.9) mm at z 0.954). Lid top z 0.9479, rim top 0.9458, stand top 0.9340. The tab is on arm R's side,
turned 4-5 degrees toward +y, its end 11.0 mm from C.

1. Arm L, jaws 18: to C + (-39.9, 0) mm at z 0.962 (30-degree tilt); `joints: true` to C + (-20.0, 0) mm, z 0.95034 at
   55 degrees of tilt (`"rot": [[-0.5736,0,0.8192],[0,1,0],[-0.8192,0,-0.5736]]`); straight to C + (-3.6, 0) mm,
   z 0.93887 at 0.005 m/s: the finger ends are then 0.5 mm past the tube's axis, 2 mm above the stand, one each side.
   From here arm L's camera looks down on the lid from 25 degrees off vertical, 0.14 m away: measure the lid's
   heights there after every command (bright pixels at z 0.944-0.956; they repeat to 0.05 mm).
2. Close the pinch in small steps: 11.0, 10.7, 10.5, 10.3, 10.15, 10.0. At 10.0 the jaws stand at 10.08 mm and read
   7.5 N. STOP THERE: a light pinch is enough. (What fable_01 lacked was any hold, not a 20 N one.)
3. Arm R, jaws 0, 60-degree tilt: to C + (28.2, 0.7) mm at z 0.96, down to 0.9424; slide in -x at 0.003 m/s to
   C + (12.7, 0.7) mm (1.7 mm inside the tab's end); up 1.5 mm; then 0.3 mm per command at 0.001 m/s.
4. The tab starts to rise at arm R's tool z about 0.9449; the lid unsnaps 1.2-1.5 mm of tab lift later (plate slope
   a little over 4 degrees), at tool z 0.9466 here. The hinge side rose only 0.2 mm; the pinch reading never changed.
   Neither arm's numbers show the touch or the unsnap: only the pictures do (the plate's readings vanish).
5. The unsnapped lid stands upright, leaning on arm L's fingers (10.1 mm apart, the lid is 12.6 wide). Arm R's point up
   to z 0.952, over to C + (8.9, 0) mm, down to 0.9504 (0.4 mm over the rim's side, as a roof; whether it is needed is
   untested); arm L jaws 10.3, 10.5, 20, 30, then back along its tool axis; both arms away. The lid goes on to about
   130 degrees; the tube turns about 40 degrees about its own axis as the pinch lets go but stays in its hole.

## What is known to work (CHECKED by the scoring in fable_01)

- Views: arm L at its 30-degree outward tilt, tool point 41 mm to -x of the tube at z 0.954: its camera looks
  straight down on the lid from 0.15 m. Arm R tilted 60 degrees outward (`"rot": [[0.5,0,-0.866],[0,-1,0],
  [-0.866,0,-0.5]]`) with its tool point about 75 mm to +x of the tube and 45 mm above the lid: its camera shows the
  tab's edge and the space under it. Each camera sees the other arm's fingertips.
- The tab is on the +x side (toward arm R), the hinge strap on -x. The tab is thin (underside about 1.2 mm below the
  lid's top) with open space under it down to the stand's top, 12 mm below.
- Hooking the tab: arm R with its jaws at 0 is one sharp point, 5 mm beyond the tool point. At 60 degrees tilt it
  slides in under the tab from +x without touching anything: from 12 mm outside the tab's end, 15.5 mm in -x, with
  the tool point 5.5 mm below the lid's top (`notes.md`, fable_01 step 3, has that episode's coordinates); the ridge
  behind the point meets the tab's outer edge when it is then raised about 1.5 mm.
- The lid unsnaps within 2 mm of lift at the tab, and stays open once free.

## The hold: what fable_02 found (it was cut off before lifting the tab; NOT yet proven against a lift)

- Pressing on the LID holds nothing: the closed lid gives way (about 0.45 N per mm) and sinks into the tube's mouth
  while the tube stays put. Press THROUGH the lid onto the tube: about 2.3 mm past first touch the pressing finger
  meets the rim (the reading jumps from 1.0 to 3.3 N there, then climbs 0.7-0.8 N per 0.1 mm). At the cut-off the
  reading was 5.5 N on the finger (about 8 N straight down); about 1 mm more of command would give the 20 N wanted.
- How to press so that it shows: arm L tilted 45 degrees and rolled a quarter turn so that ONE finger of the open jaws
  (30 mm) presses straight down, and it is the finger whose push is the FIRST of the two readings (the tool's -y
  side): `"rot": [[0,-0.7071,0.7071],[-1,0,0],[0,-0.7071,-0.7071]]`. The finger's own reading is the sign of the
  hold; `joints_behind_their_commands_rad` shows nothing below 1 N and only 0.0002 rad at 5.5 N.
- Do not take a fingertip off the lid again before it is open: when fable_02 did, the tube turned 36 degrees about its
  own axis (it turns freely) and the tab had to be found again.
- With the lid pressed in, the tab hangs about 5 mm low and fable_01's way in under the tab would run into the stand's
  top. Untested idea of the driver: hook arm R's point under the tab FIRST (at its normal height), then bring arm L
  down through the lid onto the tube, then lift the tab 0.3-0.5 mm per command (5-7 mm in all), watching arm L's
  finger reading and the rim's height; after the unsnap take arm R out first, then raise arm L slowly.
- The tab's end is 11.3 mm from the lid's centre.

## The body pinch: what fable_03 found (holds to 9 N; NOT yet tried against a tab lift)

- Arm L can pinch the tube's bare body in the 9.8 mm between the stand's top and the rim, touching neither rim nor
  lid: 55 degrees of outward tilt (`"rot": [[-0.5736,0,0.8192],[0,1,0],[-0.8192,0,-0.5736]]`; 60 degrees is refused
  here), jaws closing along y, finger ends at the tube's axis in x and 2.0 mm above the stand's top. Path that worked:
  jaws 18; straight to 36 mm on arm L's side of the tube at z 0.962 with the 30-degree tilt, y on the tube's;
  `joints: true` to 20.5 mm short along the tool's axis at the 55-degree tilt; straight in along the tool's axis at
  0.005 m/s (`notes.md`, fable_03 cmd 3, has that episode's coordinates).
- The jaws meet the body at about 10.65 mm. Readings: 3.5 N at 10.34 mm, 7.0 N at 10.03, 9.2 N at 9.85; the tube did
  not rise and the lid did not move. The pinch is soft (about 12 N per mm of closing) and sits on the last 1-1.5 mm of
  the fingertips on a tapering body.
- NEVER tighten it by a big step: commanded 9.75 -> 8.4 mm in one go squeezed the tube out of the fingertips and out
  of the stand, with no reading in between. Steps of 0.1-0.2 mm, looking at the lid after each. A sign of slipping:
  the jaws close further with little gain in the reading.
- Whether 9 N of pinch holds against the tab's 20 N is unknown, and by friction alone it is doubtful: think of the
  pinch as what keeps the tube from tipping and turning, and get the 20 N from somewhere that pushes DOWN (next
  section), or raise the pinch in small steps and see how far it goes before the jaws start to slip.
- For measuring the lid once black fingers stand beside it: keep only bright pixels (grey above 170) between
  z 0.944 and 0.956; a height band alone picks up finger surface and a circle fit goes 2 mm wrong.

## The keeper's reasoning from the episodes and the stated 20 N (UNPROVEN: nobody has tried it)

- What comes up at the tab must be held down somewhere: lifting the tab with about 20 N lifts the tube with 20 N
  unless something pushes the tube down at least that hard. fable_01's light fingertip could not; fable_02's 8 N
  would not have been enough either. Get the hold to 20 N or more BEFORE the tab carries any load, and watch both
  arms' readings while the load comes on.
- Where the hold sits matters as much as how hard it is. The lid turns about its hinge strap (the -x edge). A push on
  the lid's middle or on its tab side holds the lid SHUT and has to be overcome by the tab as well; a push on the
  hinge side (within 2-3 mm of the strap) lets the lid turn. fable_02's fingertip stood 2.5-4 mm from the lid's
  centre toward the hinge: further toward the strap would be better.
- Lifting the tab against a hold, and pushing the hinge side down against a support under the tab, are the same
  turn of the lid. The second never pulls the tube up: with arm R's point parked under the tab (touching its
  underside, not lifting), arm L pressing the hinge side down turns the lid open about arm R's point, and everything
  arm L does pushes the tube INTO its stand. The lid needs only a few degrees (1-2 mm at the tab or at the hinge
  side) to unsnap. Go in 0.2-0.3 mm steps and look at the lid's heights (tab end, centre, hinge side) after each.
- After the unsnap the lid wants to spring open but arm L's finger is on it: take arm R away first, then raise arm
  L slowly and straight up so that the tube is not dragged along.

## What went wrong in fable_01

- Nothing but its own 1 g holds the tube in the stand: it is a cone standing loosely in its hole. Lifting the tab lifts
  the whole tube unless something presses it down with about as much force as the tab needs (about 20 N).
- A fingertip laid on the hinge strap with no push did NOT hold it: the tube tipped up under the tip and came out.

## Facts about reach here

- Arm R cannot be level over the stand: 80 degrees of outward tilt is the most, and there its fingers' undersides
  touch the stand's top below tool point z 0.948. Straight down, either arm stops at about z 1.017.
- The fingers cannot pinch the tube's body from straight above without clamping the lid: only 9.8 mm of body shows
  between the stand and the rim, under a 12.6 mm lid.

## If the tube falls out

Steps 6 to 10 of fable_01 in `notes.md` put it back (pick it lying down with a straight-down gripper, let the hole's
wall turn it upright in loosely closed jaws, drop it the last few millimetres). That episode still fails.

## When the stand is near arm L (takeover b1_05, 2026-11-26: DONE, lid centre x -0.110)

- The 55-degree pinch place is reachable down to a lid centre x of about -0.115, but with little room (1.1 degrees
  at x -0.110). The waypoint 20 mm back along the tool axis is NOT reachable there (elbow folded past its limit):
  "no joint solution reaches that pose".
- What worked: from the line-up pose (30-degree tilt, tool point 36-40 mm on arm L's side of the tube at z 0.962,
  jaws 18, y on the tube's) ONE straight move to the pinch place, turning to the 55-degree tilt on the way, at
  0.005 m/s. Then the fable_04 method unchanged: jaws 11.0, 10.7, 10.5, 10.3, then 10.15, 10.0, 9.9 (7.2 N).
- A refused arm L move cancels arm R's moves in the same command: send arm R's ready move again.
- The tube leaned 0.4 mm and turned 4 degrees as the jaws took it: measure the tab again before arm R slides under.
- Leaving: backing 50 mm along the tool axis is not possible there. Jaws 30, then 60, then straight back to the
  line-up pose, turning back to the 30-degree tilt (the approach in reverse, 0.01 m/s). The lid was not dragged.
- The takeover's notes give a three-link model of arm L's reach that predicted the room to 0.1 degree
  (`open_tube/episodes/b1_05/takeover_notes.md`).
- Same case again in takeover b1_06 (lid centre x -0.109, scored DONE): the one straight move to the pinch place
  worked a second time (1.3 degrees of room); the lid unsnapped with arm R's tool point at z 0.9465.
