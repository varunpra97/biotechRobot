# Two arms, six cell-culture primitives: Fable alone, then a local model with Fable as fallback

2026-11-25 to 27. Simulation only (Isaac Sim 6.0.1). Two Seeed reBot B601-RS arms facing each other, one program driving
both, one modelled RealSense D405 on each wrist (colour + depth). **No other camera exists.** Every layout is seen for
the first time. Every "done" below is the scoring's verdict from the simulator's true positions, which no driver and
no recipe can read. Raw lines: `results.jsonl`.

The six primitives (from the user's video): open the incubator (outer door, latch knob, glass door); unscrew a flask's
cap; tilt the flask and draw the medium out with a serological pipette; unwrap a pipette and seat it in the pipette
controller; draw 5 ml from one bottle and let it out into another; open a snap-cap tube in its stand.

## 1. Before: Fable 5.2 drives every step

| Task | Episode (seed) | Done | Commands | Fable tokens | Minutes |
|---|---|---|---|---|---|
| Incubator | fable_01 (11), empty notes | yes | 29 | 272k | 61 |
| Incubator | fable_02 (12) | yes | 9 | 196k | 48 |
| Uncap flask | fable_01 (11), empty notes | yes | 10 | 138k | 20 |
| Uncap flask | fable_02 (12) | yes | 9 | 138k | 18 |
| Tilt flask | fable_01 (11) | yes (4.63 of 5 ml) | 19 | 343k | 59 |
| Attach pipette | fable_01 (11), empty notes | yes | 23 | 386k | 71 |
| Bottle transfer | fable_01 (11), empty notes | not counted (cut off by a usage limit) | 16 | 274k | - |
| Bottle transfer | fable_02 (12) | yes (5.0 ml) | 12 | 165k | 24 |
| Open tube | fable_01 (11), empty notes | NO: lid opened but the tube came out of its stand | 33 | 351k | - |
| Open tube | fable_02 (12) | not counted (cut off before the tab was lifted) | 26 | 253k | - |
| Open tube | fable_03 (13) | NO: tube thrown out of its stand by a tightening step | 8 | 170k | 14 |
| Open tube | fable_04 (14) | yes | 19 | 227k | 27 |

Eight of the ten finished episodes done (the tube failed twice before it worked). A finished Fable episode cost 138k to 386k tokens (233k on average over the
eight done) and 18 to 71 minutes.

## 2. Teaching the local model (one-off cost)

- Labels: eight picture tours of untouched benches (253 pictures), each of twelve things marked ONCE per tour by Fable
  and carried to the tour's other pictures through the depth picture (583k tokens in four jobs); plus the points the
  Fable drivers logged while working (76 pictures, no extra cost).
- Model: Qwen3-VL-4B with a LoRA adapter, 4-bit, on the RTX 3080 Ti: 57 minutes of training alone on the card,
  3.0 GB to serve, 4-5 s per picture. It answers one kind of question: "where is X in this picture".
- On a held-out layout its points land a median 1 to 15 pixels from Fable's (bottle mouths 1-5, controller handle 3,
  flask 7, latch knob 7, wrapper lip 9, tube tab 10, door handle 15); it said "not there" of a thing that was in the picture 7 times, and "there" of 6 of the 306 that were not.
- Recipes: each task's skills file written as a program (`fable_lab/twoarm/recipe_*.py`). The model fills the blanks
  (two or three points per episode); everything else is measurement by depth and stated sizes, moves, and checks with
  numbers the robot itself has. A failed check stops the recipe and calls Fable.

## 3. After: the local model drives, Fable is called only when a check fails

| Task | Episode (seed) | Done | Commands | Small-model calls | Fable calls | Fable tokens |
|---|---|---|---|---|---|---|
| Incubator | local_01 (23) | yes | 14 | 2 | 0 | 0 |
| Uncap flask | local_01 (21) | yes | 13 | 2 | 0 | 0 |
| Bottle transfer | local_01 (22) | yes (5.0 ml) | 9 | 3 | 0 | 0 |
| Tilt flask | local_01 (24) | yes (4.57 ml) | 16 | 2 | 1 takeover | 159k |
| Tilt flask | local_02 (26) | NO: arm L's camera brushed the pipette's tip | 11 | 2 | 0 | 0 |
| Tilt flask | local_03 (27) | yes (4.43 ml) | 17 | 2 | 0 | 0 |
| Attach pipette | local_01 (25) | NO: nose 3 mm off, never seated (*) | 16 | 2 | 0 | 0 |
| Attach pipette | local_02 (28) | yes (*) | 15 | 2 | 0 | 0 |
| Attach pipette | local_03 (29) | not counted (stopped before touching anything) | 2 | 1 | 0 | 0 |
| Attach pipette | local_04 (30) | yes | 17 | 2 | 0 | 0 |
| Open tube | local_01 (31) | yes | 15 | 2 | 0 | 0 |

(*) keeper-assisted, not clean: the recipe stopped on a check and the keeper changed the recipe and resumed the same
episode instead of calling Fable (see section 4).

Counting only clean runs (no keeper hand in the episode): **7 of 8 done; 6 of the 8 with no Fable call at all; one
with one Fable takeover; one failed.** All six primitives have at least one clean run that the local model
finished alone. 22 small-model calls in all eleven runs; one Fable call, 159k tokens.

Per finished episode, Fable alone against local model with fallback:

| Task | Fable alone | Local model + recipe |
|---|---|---|
| Incubator | 196k-272k tokens | 0 |
| Uncap flask | 138k | 0 |
| Bottle transfer | 165k | 0 |
| Tilt flask | 343k | 159k in the first run, 0 in the last |
| Attach pipette | 386k | 0 |
| Open tube | 227k (after three attempts that did not do it) | 0 |

## 4. Where the local side needed help, and what was changed

Five episodes stopped or failed. Every time the cause was in the RECIPE's numbers, not in the small model's points: every point it gave passed its check.

1. **Tilt, local_01: Fable takeover.** The recipe stopped with the pipette's tip 8 mm inside the neck: pipette 1.6 mm
   off its expected line (limit 1.5). Cause: the controller handle's back face leans, and the recipe measured it 20 mm
   below where the jaws close, so the grip was 1.6 mm shallow. Fable measured the offset, shifted arm R and finished in
   5 commands. Change: the recipe allows for the lean, and measures the pipette in the grip and uses the number.
2. **Tilt, local_02: failed.** With the flask lying 11 mm nearer arm R than in Fable's episode, arm L's camera housing
   (which stands 11 cm out and 10 cm above the fingertips when the gripper points straight down) brushed the parked
   pipette's tip. The recipe's check caught the displaced pipette at the first stop in the neck; no takeover was spent
   on a spoiled pipette. Changes: the flask is carried 2 cm lower; the scoring now fails any touch of the pipette by
   the robot (no earlier counted episode had one).
3. **Attach, local_01: failed, keeper-assisted.** Stopped on a hold check that was too strict (the paper sleeve's push
   varies from 4 to 21 N); changed to tighten a light hold, resumed. Then the nose went over the mouthpiece 3 mm
   off-centre and never seated: the controller sits differently in arm R's jaws each time, and the recipe had placed
   the nose by arm R's joints alone. The recipe's final check reported it.
4. **Attach, local_02: done, keeper-assisted.** The new measurement of the nose (a cone fitted to arm L's depth) had
   slid along the nose's axis and failed its own quality check; changed to take that position from the opening's
   edge, resumed; seated 0.3 mm off the axis.
5. **Attach, local_03: not counted.** The rack was measured correctly, 14.8 mm from Fable's, and refused on a 14 mm
   range limit that was the keeper's mistake. Stopped before anything was touched; limit widened; local_04 ran clean.

## 5. Open tube: the hard one for Fable

Four Fable attempts, 1.0 million tokens, one success (`open_tube/skills.md` has all of it):

- fable_01 hooked the tab and opened the lid, and the tube (1 g, standing loosely in its hole) came out with it.
- fable_02 pressed on the tube through the lid; the lid sank; cut off by a usage limit before the tab was lifted.
- fable_03 found a hold that leaves the lid free, arm L pinching the tube's bare body in the 10 mm between the stand
  and the rim, and then threw the tube out by tightening the pinch in one big step.
- fable_04 used that pinch lightly (7.5 N, never tightened) and lifted the tab 0.3 mm per command: the lid unsnapped
  after 1.2-1.5 mm, the tube stayed within 1.2 mm of its seat. What the earlier drivers lacked was any hold, or
  patience with one; not force.

The recipe written from fable_04 opened the tube on a fresh layout at its first live run with no Fable call.

## 7. Success rates: batch 1, six fresh layouts per task (2026-11-26)

The user asked for more layouts per recipe. 36 episodes, seeds 41-76, never seen by any driver, label or recipe; one
simulator at a time beside the model's server; **the recipes were not changed during the batch** (checksums in
`batch1/recipes.md5`, checked at the end). When a recipe stopped, Fable took the episode over as in section 3. Rows:
`batch1/status.jsonl` and `results.jsonl` (`"batch": "batch1"`); runner `fable_lab/twoarm/batch5.sh`.

| Task | Layouts | Done, no Fable call | Done after a Fable takeover | Not done | Fable tokens | Fable tokens per episode | Fable alone, per done episode | Minutes per episode without Fable |
|---|---|---|---|---|---|---|---|---|
| Incubator | 6 | 5 | 1 | 0 | 182k | 30k | 196k-272k | 24.6 |
| Uncap flask | 6 | 6 | 0 | 0 | 0k | 0k | 138k | 9.7 |
| Bottle transfer | 6 | 6 | 0 | 0 | 0k | 0k | 165k | 12.7 |
| Tilt flask | 6 | 3 | 1 | 2 | 462k | 77k | 343k | 21.0 |
| Attach pipette | 6 | 5 | 1 | 0 | 209k | 35k | 386k | 21.9 |
| Open tube | 6 | 4 | 2 | 0 | 355k | 59k | 227k | 6.4 |
| **All** | **36** | **29** | **5** | **2** | **1208k** | **34k** | 233k average | |

- **29 of 36 done by the local model and its recipe alone (81 %); 34 of 36 done with the Fable fallback (94 %).** With
  six layouts per task the per-task numbers are counts, not rates: the 95 % range for 29 of 36 is roughly 65 to 90 %.
- Fable was called 7 times, always as a takeover, 1.21 million tokens in all: 34k per episode over the batch against
  233k per done episode when Fable drives alone. A takeover cost 140k to 209k, about as much as a whole Fable episode
  of the simpler tasks, because the teacher first reads itself in.
- The small model answered 78 point questions. No recipe check rejected any of them and no stop traces back to a
  point: all seven stops came from the recipes' own numbers and paths.
- Every "done" the recipes claimed was true: no episode was believed done and scored not done.
- The batch took about 11 hours of wall time for 36 episodes (6 to 25 minutes each without Fable).

The seven stops, by cause (each is a fault of a recipe, known precisely, and NOT yet fixed):

| Cause | Episodes | Outcome | What the recipe should do |
|---|---|---|---|
| Tilt: arm L's camera housing knocks the parked pipette when the flask lies near arm R (grip x about -0.08) | tilt b1_02, b1_06 | both NOT done (a touched pipette fails the task; no takeover can undo it); 322k tokens | bring arm L in from behind and low, or swing arm R aside first; compare arm R's depth of the controller's head before and after, and stop at once on a jump |
| Tube: the approach waypoint has no joint solution when the tube stands near arm L (lid centre x about -0.11) | tube b1_05, b1_06 | both done after takeover; 355k tokens | go to the pinch place in one straight move (worked twice) |
| Tilt: the recipe's reading of the pink column stops at a printed ring | tilt b1_05 | done; the call was a false alarm; 140k tokens | read against the bare bench, bridge the ring lines |
| Incubator: knob height carried over from earlier episodes, 1 mm off here | incubator b1_02 | done after takeover; 182k tokens | measure the knob's height in the picture; re-seat once before calling |
| Attach: the sleeve pull lost the sleeve after 84 mm | attach b1_06 | done after takeover; 209k tokens | check arm L's finger push after the pull; pull in slow stages with a deeper hold |

Five of the seven stops are of two kinds that depend only on where a thing stands, so they would recur at about the
same rate until the recipes are changed. The takeovers' findings are in each task's `skills.md`; the recipes
themselves are as they were, so that these counts describe one fixed version.

Not part of the counts: the runner's first start failed on a wrong `timeout` program before any episode began, and
its leftover process later wrote a second quit into the finished episode `open_tube/b1_01` (removed; the score was
already written).

## 8. What this does and does not show

- Sections 3 to 5 are single demonstration runs; section 7 has the counts over six fresh layouts per task. Six per
  task is still few: a fault that shows once in twenty layouts would mostly be missed.
- The recipes replay what one or two Fable episodes found, moved to what they measure. They cover the layouts' stated
  spread (things stand 8 to 15 mm and a few degrees differently); nothing wider was tried.
- Simulation only. The depth model follows the D405's published error; friction, the paper wrapper, the liquid and
  the snap fits are simplified, and the scoring's tolerances (for example 1.5 mm to seat the pipette) are the
  simulator's, not measured on real parts.
- The keeper's untested idea for the tube (support the tab, press the hinge side down) was not needed and was never
  tried.
- Known weak spots: the tilting recipe reads the pipette's volume 0.3 ml low, close to its own 4.0 ml limit; arm L's
  camera housing passes within 4 cm of the parked pipette; the end piece of the wrapper comes off by a full-force
  grip that throws it, not by a pull.
