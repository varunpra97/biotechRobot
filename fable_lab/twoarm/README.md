# Two arms, six cell-culture primitives (`fable_lab/twoarm`)

Two Seeed reBot B601-RS arms face each other across a bench, 0.90 m apart, each with a RealSense D405 on its wrist.
One program drives both arms. **The only cameras are the two wrist cameras (colour + depth).** There is no third-person
camera anywhere: not in the scene, not in the videos.

Six tasks, each started from a prepared bench (`--task`):

| task | what has to happen |
|---|---|
| `incubator` | open the outer door by its handle bar, turn the latch knob of the glass door, open the glass door |
| `uncap_flask` | one arm holds the lying culture flask, the other unscrews its cap |
| `tilt_flask` | one arm tilts the open flask, the other draws the medium out with the serological pipette |
| `attach_pipette` | unwrap a serological pipette and seat it in the pipette controller's nose without touching it bare |
| `pipette_transfer` | draw 5 ml from the media bottle and let it out into the empty bottle |
| `open_tube` | open a snap-cap tube while it stays in its stand |

Results, costs and what is still open: `data/twoarm/RESULTS.md` and `data/twoarm/STATE.md`.

## The three levels

1. **Fable alone** (`data/twoarm/BRIEF.md`): a Fable agent looks at the wrist pictures, measures with `client.py`
   and sends moves. Its notes become `data/twoarm/<task>/skills.md` and `notes.md`.
2. **Small model** (Qwen3-VL-4B + LoRA, `onecam/train_lora.py`, `onecam/vlm_server.py`): answers one kind of question,
   "where is X in this picture", for the twelve things of `data/twoarm/features.json`.
3. **Recipes** (`recipe_<task>.py`): a task's skills file written as a program with blanks. The small model fills the
   blanks; the recipe measures by depth and the stated sizes, moves both arms, and checks every step with numbers the
   robot itself has (depth, jaw width and push, joint lag). When a check fails it stops (exit code 3,
   `need_teacher.json`) and Fable answers that one question (`teacher_answers.json`) or finishes the episode.

Nothing that drives reads the simulator's true positions. `mech.py`'s `truth()`/`judge()` are for scoring only and are
written to `<episodes>/_private/`. Scripts marked KEEPER (`keeper_incubator.py`, `TWOARM_KEEPER_DOOR`) know positions;
they are for checking the scene and for picture tours, never for counted episodes.

## Files

| file | what it is |
|---|---|
| `parts.py`, `layout5.py`, `scene5.py`, `mech.py` | the objects, where they stand, the scene, and the mechanisms (door catch, latch, thread, liquid, wrapper, pump) with the scoring |
| `server.py` | the simulator: one program, both arms, file-based commands; writes `obs_NNNN_{L,R}{W,D}.png` and `out_NNNN.json` |
| `tasks5.py` | task texts and stated sizes (`task.json`) |
| `client.py` | a driver's helpers: send, crop, depth, ray, triangulate, project |
| `capture5.py`, `sheets5.py` | a picture tour of an untouched bench, and contact sheets of it |
| `labels5.py` | Fable marks each thing once per tour (`points.jsonl`); the mark is carried to every other picture by depth |
| `eplabels5.py` | labels from the points a Fable driver logged while working (the working views) |
| `recipe5_base.py` | what recipes share: the small-model question, the teacher hand-over, resuming |
| `recipe_incubator.py`, `recipe_uncap.py`, `recipe_tilt.py`, `recipe_attach.py`, `recipe_transfer.py`, `recipe_opentube.py` | the recipes, one per task |
| `run_recipe.sh` | waits for a started simulator, sends the first look, runs or resumes a recipe |
| `batch5.sh`, `batch5_watch.sh`, `batch5_row.py` | a queue of episodes run one after the other with the recipes frozen; waits for the keeper when a recipe wants the teacher; one scored row per episode |
| `replay5.py` | sends a finished episode's recorded commands to a fresh simulator on the same seed, to get its wrist-camera video (into `data/twoarm/_replays/`); reports how far the pictures and the score are from the original |
| `make_summary_video.py` | one video of the six primitives, each driven by Fable and by the local model, plus one takeover; built from wrist-camera recordings only -> `data/twoarm/summary_video/` |
| `teacher5.py` | after Fable has answered a recipe's point call: copies its answer to where the recipe looks |
| `ref/` | a Fable driver's successful moves that a recipe replays, shifted to what it measures |

## Running

From `biotech-lab-robotics`. The simulator is its own long-lived job; start it first and wait for `task.json`.

    OMNI_KIT_ACCEPT_EULA=YES ../.venv-isaac/Scripts/python.exe fable_lab/twoarm/server.py \
        --out ../data/twoarm/<task>/episodes/<name> --seed N --task <task> --idle_s 7200
    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/client.py ../data/twoarm/<task>/episodes/<name> send '{"op": "look"}'

Then either hand the episode to a Fable agent with `data/twoarm/BRIEF.md`, or run a recipe (the small model's server
must be up):

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/vlm_server.py --adapter ../models/twoarm_point_r1
    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_<task>.py ../data/twoarm/<task>/episodes/<name>

Training the small model (ALONE on the 12 GB card: no simulator beside it):

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/labels5.py "<task>/cap_10*" ...       # tours
    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/eplabels5.py "<task>/fable_0*" ...    # drivers' episodes
    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/train_lora.py --out ../models/twoarm_point_r1 \
        --train "twoarm:<task>/<glob>" ... --val "twoarm:<task>/<glob>" --epochs 2.5

## Facts that cost time to find

- Card memory: one two-arm simulator takes about 3.6 GB, the small model's server 3.2 GB. Two simulators fit, or one
  simulator and the model; not three things. Start two simulators one after the other, never at the same moment.
- The arms can point the gripper only in the vertical plane running outward from their own axis (a few degrees
  sideways at most), and never inward. Arm R close to its own axis must be exactly in its plane.
- Paper is gripped by width (`grip_mm` 10.5 on the 14 mm sleeve), never with a small `grip_mm`.
- The pump counts air as well as liquid: what is in the pipette is read from the picture.
- With a gripper pointing straight down, its camera stands about 11 cm outward and 10 cm above the fingertips: it can
  hit what the other arm holds.
- The pipette controller sits a little differently in arm R's jaws every time (its nose leaned 26 to 29 degrees):
  measure the nose or the pipette with arm L's depth; do not place them from arm R's joints.
- The snap-cap tube weighs 1 g and stands loosely: a light pinch of its body (7 N) holds it; a hard one throws it out.
