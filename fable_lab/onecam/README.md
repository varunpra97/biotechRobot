# onecam: two tasks with ONE wrist camera, a small model driving, Fable for edge cases

Started 2026-11-24 at the user's request, replacing the two-camera work in `fable_lab/distill_usb` (set aside).
The real robot will have one RealSense D405 on the wrist (colour + depth) and no third-person camera, so everything
here starts from first sight with that one camera. Simulation only.

Tasks: `usb` (scene 4: plug a USB-A plug into a sideways socket) and `tube` (scene 3: take a capped tube from the
work stand, seat it in the centrifuge's rotor, let go and get clear, take it out again, stand it back in its hole).

Results and numbers: `data/onecam/RESULTS.md` and `data/onecam/results.jsonl` (not here, so this file cannot go stale).

## The camera

`server.py` wraps scene 3's and scene 4's own servers without editing them: the driver gets `obs_NNNN_W.png`
(colour) and `obs_NNNN_D.png` (depth). The original servers' two videos both include a third-person view: they are
kept but stored apart, in `data/onecam/_third_person_not_used/<task>/`, and nothing uses them (user, 2026-11-26). `depthsim.py` turns the simulator's exact distances into what a D405 would report: nothing nearer
than 7 cm, an error that grows with the square of the distance (0.07 mm at 0.1 m, 0.6 mm at 0.3 m), and no reading
on the background just left of anything near. Still cleaner than a real camera (no trouble with shiny or clear
plastic, sharper edges). `ONECAM_CAMERA=d435i` models a D435i instead (tried on 2026-11-24 and dropped by the user:
no depth nearer than about 20 cm).

## The order of work (as the user asked)

1. **Fable alone**, from first sight: a fresh Fable driver per episode with `data/onecam/<task>/BRIEF.md`; its notes go to
   `notes.md`, the keeper rewrites `skills.md` after each scored episode. Drivers log every pixel they identify in
   `points.jsonl`.
2. **Labels from Fable's work**: `labels.py` gives each identified pixel a 3-D place from the depth picture and
   projects it into the episode's other pictures (a thing that is carried keeps its place in the gripper while held).
   `capture.py` takes picture tours of fresh layouts; Fable marks one or two pictures of each (`POINT_BRIEF.md`) and
   the same spreading labels the rest. For the rotor, one marked hub and one marked empty bore give all 24 places
   (`rotor.py`), and each picture's answer is the empty bore nearest its middle. (The small model did not learn that
   one: see below. The recipe reads how the rotor is turned from depth round the ring, `rotor.phase_by_depth`.)
3. **Small model**: `train_lora.py` (LoRA on Qwen3-VL-4B, 4-bit) learns to answer "where is X in this picture"
   (`vlmio.py`, the things per task in `data/onecam/features.json`); `vlm_server.py` serves it beside the simulator.
4. **Recipes**: `recipe_usb.py` and `recipe_tube.py` are the two skills files written as programs (`recipe_base.py`).
   The small model fills in where things are; `geom.py` measures with the depth picture and the stated sizes; every
   step is checked with numbers the robot has itself. A failed check stops the recipe with exit code 3 and
   `need_teacher.json`: Fable then answers one picture (`POINT_BRIEF.md`; `teacher.py` hands its answer to the
   recipe) or finishes the episode (`TAKEOVER_BRIEF.md`). Each call's cost goes into the episode's
   `teacher_costs.jsonl`.
5. **Teach again**: `labels.py` on the recipe episodes turns the teacher's answers into labels, and the model is
   trained again with them (`models/onecam_point_r2`: it had never been right about the stand's empty hole, with 11
   pictures of it; with Fable's answers from three recipe episodes it is 1.6 px off on a fourth).

Nothing in the loop reads the simulator's true positions. `score.py` is the only program that opens `_private`.

## Running

From `biotech-lab-robotics` (check the GPU guard first):

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/vlm_server.py --adapter ../models/<adapter> &
    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/recipe_usb.py  <episode> --seed N
    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/recipe_tube.py <episode> --seed N
    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/score.py usb|tube "<glob>"

A recipe episode whose simulator must outlive a stop for the teacher: start `server.py` yourself as a long-lived job
(as below), then run the recipe on that episode name; run the same command again after the teacher has answered.

A Fable-only episode: start `server.py --scene usb|tube --out <dir> --seed N [--task roundtrip]` under
`.venv-isaac` as a long-lived background job, send one `look` with `client.py`, hand the folder to a fresh driver.

## Things found while building it

- A simulator started from a short shell command dies when that command returns: start it as a long-lived job.
- Training takes about 8.5 GB of the 12 GB card in all (5.6 GB of it the model's own). Beside the USB simulator the
  card read 11.3 GB and training kept its normal pace (about 57 steps a minute). Beside the TUBE simulator the card
  was full (11.97 GB) and both crawled: 240 training steps in 3.4 hours, and 15-20 minutes per simulator command
  instead of 1-2. Do not train while the tube simulator runs. Check the log's time stamps before calling a job stalled.
- A pixel on a thing's edge has the background in half its depth window: take the nearer readings, not the median.
- A patch of depth readings at a thing's top height also catches a strip of its side wall on the camera's side: use
  the patch's extents, not its centroid.
- A held tube is not on the tool's axis: 0.3-0.4 mm toward tool -y in every grasp so far. A circle of the tube's
  radius fitted to the depth readings on its body, in the tool's frame, finds it within 0.04 mm of the scoring
  (`recipe_tube.held_tube`); the same frame gives a cap's place between the open jaws (`cap_in_jaws`, within 0.05 mm).
- The small model learned five of the six things it was first taught to 2.5-5 px, but not "the empty rotor bore
  nearest the picture's middle" (73-108 px): its points land on the ring, not on a mouth.
- A tube that comes back from the rotor leaning across the jaws must not be driven to the bottom of the stand's hole
  with the jaws shut: the hole straightens the body against the held lid and the lid comes unlatched (rc_206).
- A recipe step that moves must be recorded as done before anything after it can stop the run, or a resumed run
  repeats the move (rc_201: a second lift into a joint limit).
- The two bright lips of the USB socket are not symmetric; the opening's middle comes out right from the depth
  readings on its floor, wall to wall (checked against the scoring on Fable's three episodes: within 0.03 mm).
