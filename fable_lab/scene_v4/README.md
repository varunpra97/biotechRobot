# scene_v4: plugging in a USB cable with the reBot arm (readme for agents)

Scene 4 is an empty desk with ONE Seeed Studio reBot Arm B601-RS bolted to it (the arm, gripper and wrist camera of
scene 3), a USB Type-A socket fixed in a small block on the desk with its opening facing sideways, and a USB Type-A
plug lying flat on the desk at the end of a 0.30 m cable. Task `insert`: push the plug fully into the socket and let
go. The model that drives it (Fable in the loop) gets the wrist camera's and one fixed front camera's pictures, the
robot's own state and what its motors feel; nothing else. Started 2026-11-14 at the user's request. Simulation only.

Read this first if you are an agent picking this work up. Keep it current.

## Rules that hold here

- Fable in the loop only: no scripted skills for results, and the simulator tells the driver nothing about where the
  socket or the plug is. Ground truth is written only to `data/scene_v4/fable/_private/` and is for scoring.
- `sim/keeper_check4.py` READS the ground truth. It is for checking the mechanism (fit, forces), never a result.
- Scene 2's and scene 3's files are shared with other work; scene 4 imports them and changes nothing in them.
- Check the GPU guard before starting the simulator (`vision_pipeline/isaac_validation/gpu_guard.sh`, exit 0 = busy).
- Commit only when the user asks.

## Files

| Where | What |
|---|---|
| `layout4.py` | Every dimension of plug, socket and cable (which are from the USB specification and which are estimates), where things stand, the front camera, and `plug_in_socket()` (how far in, how far off). |
| `sim/scene4.py` | Builds desk, socket, plug, cable, arm and cameras. Plug and socket are made of plain boxes so the collision shape is exactly the stated dimensions. |
| `sim/loop4_server.py` | The command server (scene 3's commands, plus `arm.push_at_tool_N` in every state and `"max_push_N"` on a move). `LOOP4_FORCE_LOG=1` logs every contact force on the plug; `LOOP4_NO_CABLE=1` leaves the cable off. |
| `sim/loop4_client.py` | Sends one command; `crop`, `tri`, `project` helpers. |
| `sim/keeper_check4.py` | Keeper's scripted insertion with deliberate offsets (reads ground truth). |
| `data/scene_v4/fable/BRIEF.md`, `skills.md`, `notes.md`, `results/episodes.jsonl` | As in scene 3: what a driver is told, skills for this robot on this task, drivers' notes, one line per episode. |
| `previews/` | Pictures and videos. |

## Running an episode

From `biotech-lab-robotics`, with PY = `../.venv-isaac/Scripts/python.exe`:

    OMNI_KIT_ACCEPT_EULA=YES $PY fable_lab/scene_v4/sim/loop4_server.py --out ../data/scene_v4/fable/<episode> --seed N

Wait for `task.json`, send a first look with the client, hand the folder to a fresh driver (general-purpose
subagent on the Fable model) with `BRIEF.md`, `skills.md`, `notes.md`. Afterwards read `_private/episodes.jsonl`,
add a line to `results/episodes.jsonl`, convert `two_views.mp4` to H.264, revise `skills.md` and this file.
The seed moves the socket (15 mm, 12 degrees) and the plug (25 mm, 20 degrees).

Success (ground truth): shell tip within 0.75 mm of the socket's back wall (10.0 mm in), within 3 degrees of the
socket's axis, and the jaws opened.

## What is modelled and what is not

- Modelled: the plug's shell (12.00 x 4.50 x 11.75 mm) with its cavity, the socket's opening (12.50 x 5.12 mm) with
  its tongue (1.84 mm) in the cavity's half, so the plug only goes in the right way up; 0.25 mm of room a side;
  lead-in lips (0.75 mm of capture a side, estimated); friction; a jointed cable (12 segments) that drags on the desk.
- NOT modelled: the socket's spring contacts and latches. A real USB-A socket takes up to 35 N to push in and at
  least 10 N to pull out; here an aligned plug slides in with under 1 N and is held only by friction. The plug
  always starts the right way up.
- Estimates (marked in `layout4.py`): the moulded grip's size, plug mass, lip size, tongue width, cable stiffness
  and mass, all friction values, the gripper's 60 N.

## Keeper's checks (2026-11-14, seed 1, contact forces logged)

| Case | Outcome |
|---|---|
| Lined up | In to 10.0 mm with under 1 N; 18 N at the back wall; stayed in when let go. |
| 0.5 mm high, 3 degrees turned | In to 9.7 mm; 1-8 N sideways on the way. |
| 0.6 mm to one side | Stuck at the mouth 0.27 mm off (room 0.25 mm) under 15 N; 10-13 N sideways read at the tool. |
| 2.0 mm to one side | Stopped on the block's face. |

The plug's weight on the desk read 0.10 N (8 g plug plus the cable's first part). The arm's push estimate read
0.0-0.1 N in free air and within about 3 N of the contact forces when pushing.

## Faults found and their state

| Found | Fault | State |
|---|---|---|
| 2026-11-14 | Working the arm's push out from servo lag gave 10-50 N with nothing touched (servos so stiff that rounding reads as torque). | Fixed: uses the engine's reported joint efforts. Checked. |
| 2026-11-14 | With a 12 mm deep socket the plug's moulded grip hit the lead-in lips 1.3 mm before fully in. | Fixed: back wall at 10.0 mm, 1.75 mm of shell left showing. Checked. |
| scene 3 | `finger_push_N` second value reads about 8 N high (16 and 24 N for 16 N a side). | Not explained. Drivers are told to use the first value. |

## Results so far

| Episode | Driver's verdict | Ground truth | Note |
|---|---|---|---|
| insert_01 | done | DONE | Seed 21, 12 commands, no retries. Plug 9.71 mm in (10.0 is fully), 0.16 mm off centre, 2.6 degrees off axis (limit 3), jaws opened. Under 0.1 N of push on the way in, 12 N at the back wall. Video: `previews/videos/fable_usb_insert_01_two_views.mp4`. |

## Next

1. Repeat on new seeds for a success rate; the angle (2.6 of 3 degrees allowed) is the thin margin.
2. The sideways correction by feel has never been needed or tried: an episode that starts from a poorer measurement would test it.
3. Model the socket's spring contacts (push-in and pull-out force), then the plug starting upside down.
