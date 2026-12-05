# scene_v3: one reBot arm on the bench (readme for agents)

Scene 3 is the lab bench of scene 2 worked by ONE Seeed Studio reBot Arm B601-RS bolted to the bench top, with its
own two-finger gripper, a RealSense D405 on the maker's wrist mount (camera `W`) and one fixed third-person camera
in front of the robot, beyond the far side of the bench, facing it (camera `T`). The model that drives it (Fable in
the loop) gets those two pictures and the robot's own state, nothing else. Started 2026-11-13. Simulation only.

Read this first if you are an agent picking this work up. Keep it current: when something here stops being true,
change it in the same piece of work.

## Rules that hold here

- Fable in the loop only: no scripted skills for results, and the simulator tells the driver nothing about where
  objects are. Ground truth is written only to `data/scene_v3/fable/_private/` and is for scoring.
- Before trusting any mechanism (a grip, a spring, a latch, a thread), run a keeper's check with a known force or
  weight and log contact forces. Three faults were found this way that had made earlier results meaningless (screw
  thread, fingertip friction, finger collision shapes).
- Scene 2's files are shared with other work. Scene 3 reuses `scene_v2/sim/scene2.py` to build the bench; do not
  change scene 2 for scene 3's sake without checking scene 2 still behaves (a lid fix tried on 2026-11-14 threw the
  free tubes at start-up and was taken back out).
- Check the GPU guard before starting the simulator (`vision_pipeline/isaac_validation/gpu_guard.sh`, exit 0 = busy).
- Commit only when the user asks.

## Files

| Where | What |
|---|---|
| `layout3.py` | Where the arm and every bench object stand, the tool frame, the two cameras. Explains the layout from the reach table. |
| `robot/rebot_kin.py` | The arm's kinematics (forward, Jacobian, numerical inverse), copied from the maker's URDF. Agrees with the simulator to the millimetre. |
| `robot/rebot_reach.py` | Prints the reach table (distance x height x tilt). |
| `sim/scene3.py` | Builds bench + arm + cameras. Finger collision shapes are the maker's segmented pieces (see below). |
| `sim/loop3_server.py` | The command server (file protocol: `cmd_NNNN.json` in, `out_NNNN.json` + `obs_NNNN_W/T.png` out). Tasks: `load`, `unload`. `LOOP3_FORCE_LOG=1` logs every contact force on the free tubes. |
| `sim/loop3_client.py` | Sends one command; `crop`, `tri`, `project` helpers for working from pictures. |
| `sim/assembly3.py` | Still pictures of the scene (`previews/`). |
| `data/scene_v3/fable/BRIEF.md` | What a driver is told. |
| `data/scene_v3/fable/skills.md` | Skills for THIS robot, each marked proven / checked / unproven. The keeper tunes it after every episode. |
| `data/scene_v3/fable/notes.md` | Drivers' own notes, episode by episode, and the keeper's measured facts. |
| `data/scene_v3/fable/results/episodes.jsonl` | One line per episode: the driver's verdict and the ground truth. |

The arm's model is not in this repository: `cad_source/rebot_arm/reBot-DevArm` (github.com/Seeed-Projects/reBot-DevArm,
commit 198e5a3, CERN-OHL-W-2.0; camera assets Apache-2.0).

## Running an episode

From `biotech-lab-robotics`, with PY = `../.venv-isaac/Scripts/python.exe`:

    OMNI_KIT_ACCEPT_EULA=YES $PY fable_lab/scene_v3/sim/loop3_server.py --out ../data/scene_v3/fable/<episode> --seed N --task load

Wait for `task.json`, send a first look with the client, then hand the episode folder to a fresh driver (a
general-purpose subagent on the Fable model) with `BRIEF.md`, `skills.md` and `notes.md`. When it has quit, read
`_private/episodes.jsonl`, add a line to `results/episodes.jsonl`, convert `two_views.mp4` to H.264, and revise
`skills.md` (and this file if needed).

## What the robot can and cannot do (measured)

- Reach: 0.78 m at most. Straight down only within about 0.44 m and below about 130 mm above the bench.
- Centrifuge: about 9 of the rotor's 24 places (those on the far side from the arm), and only with the wrist
  camera turned to the upper side.
- Gripper: jaw faces 0-100 mm apart; each finger pushes with up to 60 N (an estimate: the maker gives no figure).
  Holds a 1.1 g tube by its lid edge with 16 N a side through a lift and a shake (checked 2026-11-14).
- Not possible with one arm: anything needing one hand to hold and one to work (screw caps). Not ported: the
  pipette, snap-lid opening and closing.

## Results so far

| Episode | Task | Driver's verdict | Ground truth | Note |
|---|---|---|---|---|
| load_01 | stand -> rotor | not done | not done | Invalid as a test of the driver: the fingers' collision shape was wrong (see below). |
| load_02 | stand -> rotor | not done | not done | Valid. 16 commands. Tube taken from the stand, carried to a free rotor place and inserted to 8 mm short of seated; then pushed on with the jaws closed, the finger ends met the rotor's face and the tube was thrown out. Video: `previews/videos/fable_rebot_load_02_failed_two_views.mp4`. |

| load_03 | stand -> rotor | done | DONE | Valid. 22 commands. First success: tube 0.26 mm from seated, in line with the bore, lid shut. Stopped short of seated, opened the jaws, tube slid home. Video: `previews/videos/fable_rebot_load_03_two_views.mp4`. |
| unload_01 | rotor -> stand | done | DONE | Valid. 15 commands. First try: tube 0.27 mm from fully down in the stand, 0.7 degrees off upright, lid shut. Video: `previews/videos/fable_rebot_unload_01_two_views.mp4`. |

## Faults found and their state

| Found | Fault | State |
|---|---|---|
| 2026-11-14 | Each finger was one convex hull, which filled the space between the jaws; closing them shoved the tube away. | Fixed in `scene3.py` (maker's segmented finger pieces). Checked. |
| 2026-11-14 | A tube lid's snap is a spring on a 0.3 g part and gives way under a light squeeze (the same kind of fault as the screw thread). | NOT fixed. Raising the lid's and tube's turning inertia, as was done for the screw cap, threw the tubes at start-up. |
| 2026-11-14 | The jaws stop about 1.2 mm a side before a thing's nominal size. | Not explained. |
| 2026-11-14 | `finger_push_N` reads 16 and 29 N for the two fingers when the contact force is 16 N on each. | Not explained; the first value is the one that matched. |
| 2026-11-14 | The simulator once died at start-up with "Out of resource descriptors" right after another run had crashed. | Restarting worked. |
| 2026-11-14 | load_03's driver reports the tube turning in its hole when the gripper turned 40 mm above it, with no contact seen. | Not checked by the keeper. May be a simulator fault or a misreading of the pictures. |
| 2026-11-14 | The jaws first touched the same kind of lid at 12.3 mm (load_02), 12.5 mm (load_03) and 13.8 mm (keeper's check). | Not explained. |

## Next

1. `load` has one success in two valid tries and `unload` one in one: repeat both on new seeds to get rates.
2. Keeper's check of the two unexplained faults above (tube turning under the gripper, first-touch gap).
3. A move that stops on contact can still report "ok" (unload_01): look at whether the server's status should say so.
3. Fix the lid snap properly, then port the lid tasks.
