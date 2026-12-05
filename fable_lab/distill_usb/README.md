# distill_usb: a small model drives the USB task, Fable is called for edge cases

> **SET ASIDE on 2026-11-24.** This is the two-camera work (wrist + third-person). The user asked for everything to be redone
> with ONE wrist camera (colour + depth), starting from first sight. Nothing here is read by the one-camera work, which lives in
> `biotech-lab-robotics/fable_lab/onecam` and `data/onecam`. The adapter `models/usb_point_lora_r1` belongs to this set-aside work too.

Started 2026-11-23 at the user's request. Simulation only (scene 4: the reBot arm plugs a USB-A plug into a
sideways socket). The simulator and the small model share the one RTX 3080 Ti.

Results and numbers: `data/distill_usb/RESULTS.md` (written after each evaluation; not in this file so that this
file cannot go stale).

## The idea

Fable's episodes on this task left a skills file (`data/scene_v4/fable/skills.md`). Here that skill is written
down once as a program with blanks (`recipe.py`), and each episode is driven by three levels:

| Level | What it decides | Cost |
|---|---|---|
| Small model (Qwen3-VL-4B, 4-bit, with a LoRA adapter trained here) | "Where is the plug / its tip / its cable end / the block / the opening in this picture?" - about ten pictures an episode | about 3 GB of the GPU, seconds per answer |
| Recipe (`recipe.py`, `refine.py`) | Turns those points into measurements against the stated sizes, sends the moves, checks every step with numbers the robot has itself (does a box of the stated size fit the patch pointed at? do two views agree? jaw gap, push) | no model |
| Fable 5.2 (the teacher) | Called only when a check fails: a **point call** (answer the small model's question for one picture) or a **takeover** (finish the episode) | the expensive level |

Nothing in the loop reads the simulator's true positions. `score.py` is the only thing that opens `_private`.

## Distillation loop

1. `capture.py`: a fixed tour of wrist-camera views of a desk (no model, nothing touched).
2. Teacher point call on the FIRST picture of each desk (`data/distill_usb/POINT_BRIEF.md`, `teacher_tools.py`).
3. `propagate.py`: the teacher's five points seed box fits; the fitted poses are re-measured in every view and the
   named points projected into every picture. One teacher answer becomes labels on 19 pictures.
4. `train_lora.py`: LoRA on the small model from those labels (whole pictures and enlarged parts).
5. `recipe.py` runs episodes with the trained model. Where a check fails the teacher answers (that answer is a
   new label); every episode whose checks pass is turned into labels for its own pictures by
   `propagate.py --harvest`, with no teacher at all. Retrain. Repeat.

## Running it

From `biotech-lab-robotics` (check the GPU guard first; one model server, then episodes one at a time):

    ../.venv-vlm/Scripts/python.exe fable_lab/distill_usb/vlm_server.py --adapter ../models/usb_point_lora_r1 &
    ../.venv-vlm/Scripts/python.exe fable_lab/distill_usb/recipe.py <episode name> --seed N --lessons [--wide]
    ../.venv-vlm/Scripts/python.exe fable_lab/distill_usb/score.py "<episode glob>"

- Exit code 0: the recipe finished and believes the plug is in. Exit code 3: `need_teacher.json` in the episode folder
  says what the teacher is asked. For a point call, give a Fable subagent `data/distill_usb/POINT_BRIEF.md` and a job
  file (see `data/distill_usb/teacher_jobs/`), then run the same recipe command again (no `--seed`): it resumes.
  For a takeover, give a Fable subagent `data/distill_usb/TAKEOVER_BRIEF.md` and the episode folder.
- `--lessons` turns on the steps added from the teacher's takeover notes (look again when the plug is cut off by the
  first picture; go round the block to find the socket's face; take the plug's direction from agreeing tip and cable
  points; bring the gripper over the plug with a joints move). Without it the recipe is as first evaluated.
- `--wide` uses `server_wide.py`: scene 4's server with wider layouts (`USB_WIDE_LEVEL=1`: socket +-30 mm, +-30 deg,
  plug +-45 mm, +-70 deg; `=2`: socket +-40 mm, +-60 deg, plug +-60 mm, any direction). Scene 4's own file is not edited.
- A paused episode keeps its simulator (2.2 GB) for 30 minutes; more than three paused at once fills the card.

## Known gaps (each one a takeover today)

- The plug lies where the usual grip (tool x from tip to cable) has no joint solution. The teacher grips it the other
  way round and inserts with the tool turned; the recipe has no such branch yet (st2_406, st3_406, st3_410).
- The cable lies against the block, so the block's outline cannot be fitted (st3_412).
- After a carry with a large turn the wound cable turns the released plug by about 2.4 degrees (limit 3): st2_401,
  st3_401, st3_407, st3_408 all passed, but with little margin. No cable-straightening step exists.

## Files

| File | What |
|---|---|
| `simctl.py` | Start the scene 4 server, send commands, camera geometry (pixel middles are at +0.5: see below). |
| `capture.py`, `make_jobs.py` | The tour of views; (old) job files for the detailed corner labelling tried first. |
| `vlmio.py`, `vlm_server.py`, `vlmc.py` | The question, the answer format, the model server on localhost:8763 and its client. |
| `refine.py` | `box_fit`, `plug_fit` (grip + strain relief), `lips_centre`, `shell_in_hand`. |
| `recipe.py` | The episode: first look, measure socket, measure plug, pick up, line up, push in by feel, let go. Stops with exit code 3 and `need_teacher.json` when a check fails. |
| `propagate.py` | Teacher answer -> labels on all pictures; `--harvest` for finished recipe episodes. |
| `train_lora.py` | Training and `--eval-only` pointing error. |
| `teacher_tools.py` | What a teacher runs: `crop`, `put`. |
| `score.py` | Reads `_private` after the episodes: truth next to who drove what. |
| `devseeds.py` | DEVELOPMENT ONLY blob-finding seeds (`recipe.py --dev-seeds`) to debug moves; never a result. |
| `labels3d.py` | The detailed corner labelling tried first (one seed): accurate but about 225k teacher tokens a desk, dropped for point calls (about 25k a picture). |

Data: `data/distill_usb/` (episodes, briefs, teacher jobs, logs), adapters in `models/usb_point_lora_*`, base model
in `models/Qwen3-VL-4B-Instruct` (Apache-2.0, from Hugging Face). Environment: `.venv-vlm`.

## Things found while building it

- **Half a pixel.** Pixel index u is a pixel's left edge; its middle is u + 0.5. Scene 4's helpers (`tri`,
  `project`) and the formula in the replies leave this out. At 0.2 m that is 0.15 mm, and it DOUBLES here because
  the socket is measured with the gripper turned one way and the plug inserted with it turned the other: the first
  dev episodes jammed at the mouth 0.33 and 0.48 mm off. With the half pixel in, the next one seated 0.02 mm off.
- The rim round the opening stands about 0.9 mm in front of the block's face, so its place in a picture shifts with
  the camera's side angle. `recipe.py` measures it from both sides and takes the value at zero angle.
- The held shell's slope reads -0.1 to -0.9 degrees for grips that are straight (5 mm baseline); its sideways place
  repeats to 0.01 mm. The recipe uses the place and takes the shell to lie along the jaws.
- The camera is 9 mm off the tool's axis, so it sees one side wall of the held shell: the bright run is 0.1 mm too
  wide on that side. `shell_in_hand` takes it off.
- A 4B model in 4-bit beside two simulators leaves no room for training (12 GB): train with at most one simulator up.
