# Local model as the main driver, Fable as teacher and then supervisor

Asked for by the user on 2026-12-16: the MacBook is connected to the real arm (B601-DM follower, wrist D405),
the GPU (RTX 3080 Ti, 12 GB) is in the Windows PC. The MacBook's robot program should be driven by a model that
runs on the PC's GPU, and call Fable only when that model cannot go on.

Nothing here has driven the real arm yet. See "What has been checked" at the end.

## The kind of model, and why

A small **action-chunking policy** (the idea of ACT): one wrist picture (colour + depth) and the seven joint angles
go in, the next 1.5 seconds of joint angles come out, several times a second. About 23 million weights.

- It answers in tens of milliseconds, so the arm moves continuously. A Fable call takes seconds to minutes and the
  arm stands still meanwhile; the small language-and-picture model used in the simulation takes 4 to 5 s per picture.
- It learns from recorded motion, so the teacher needs no special output format: every episode Fable drives on the
  real arm is a lesson as it stands. Leader-arm demonstrations fit the same recorder and can be mixed in.
- It trains on the 12 GB card in minutes to a few hours and leaves the card nearly free. A large
  vision-language-action model (pi0.5) was measured on this card on 2026-10-17: about 7 hours per training run with
  the vision part frozen, and 8.5 GB while driving.
- Its limit: it copies what it was shown. A new object, a new place on the bench or new lighting is outside what it
  knows. That is what the Fable fallback is for, and each Fable takeover is recorded and becomes a new lesson.

How many episodes it needs on this arm is not known. Published ACT results use about 50 demonstrations per task
with the objects in roughly the same place; expect more when the layout varies.

## Who does what

| Stage | Fable | Local model |
|---|---|---|
| 1. Teach | drives every episode on the real arm (the program the MacBook already has); judges success | nothing yet; the recorder runs |
| 2. Train | - | `train.py` on the PC; a report says how far its answers are from held-out episodes |
| 3. Drive | called when the model flags its own answer, the link is down, or the arm stops; says "done", "go on", or takes over | drives |
| 4. Teach again | its takeovers are in the recordings | trained again with them |

Fable is asked when (rules in `drive.py`, class `Watch`):

- the model's four answers disagree, or the picture is unlike the training pictures, for 1 s (both limits are set
  in training from held-out episodes and stored in the model folder) -> Fable takes over;
- no answer from the PC for 1.5 s -> Fable takes over;
- the arm has not moved for 4 s, or the task has run 180 s, or (if switched on) every N seconds -> Fable looks and
  says done / go on / takes over. This is also how the end of a task is confirmed.

The web page's button switches between "Fable in the loop" (as before) and "local model first" (`ModeStore`).

## Files

Robot computer (MacBook), needs only numpy and OpenCV:

- `policyio.py` picture sizes and encoding, shared with the PC
- `episodes.py` the episode folder format and its writer
- `client.py` `PolicyClient` (ask the PC, upload episodes), `ChunkRunner` (keeps asking while the control loop runs)
- `drive.py` `ModeStore`, `Shared`, `Recorder`, `Watch`, `run_local`

GPU computer (PC), `.venv-vlm` (torch 2.6, torchvision):

- `model.py` the network and `Policy` (a trained folder, ready to answer)
- `train.py` episodes -> model folder
- `server.py` serves a model folder and takes episode uploads
- `check_episodes.py` looks over recorded episodes before training (rate, gaps, commands, pictures, depth)
- `replay.py` asks a trained model about recorded episodes and compares with what the driver did; moves nothing
- `check_code.py` runs everything once with made-up pictures
- `bench_latency.py` times one question to the model stage by stage (pack, network, the PC's share); needs only
  numpy and OpenCV, so run it on the MacBook to measure the real link

Both computers, standard library only:

- `pipe.py` text messages and files between the two computers, carried by `server.py --pipe <folder>`. The
  MacBook always makes the connection, so only the PC's one port is open. Commands are at the top of the file.

## Running

On the PC, from `tools/real_robot/policy` (paths relative to the workspace folder that holds `.venv-vlm`):

    # before the first model exists: only take uploads from the MacBook
    ..\..\..\..\.venv-vlm\Scripts\python.exe server.py --host 0.0.0.0 --allow-ip <MacBook address> --episodes ..\..\..\..\data\real_robot\episodes --pipe ..\..\..\..\data\real_robot\pipe

    # train (do not train while a simulator uses the card)
    ..\..\..\..\.venv-vlm\Scripts\python.exe train.py --episodes ..\..\..\..\data\real_robot\episodes --out ..\..\..\..\models\real_policy_r1

    # serve the model and keep taking uploads
    ..\..\..\..\.venv-vlm\Scripts\python.exe server.py --host 0.0.0.0 --allow-ip <MacBook address> --model ..\..\..\..\models\real_policy_r1 --episodes ..\..\..\..\data\real_robot\episodes

The server answers only the address given with `--allow-ip`. It also asks for a token (the text of `models/policy_token.txt`, not in git) unless started with `--no-token`.
Windows' firewall must allow the port (8770) from the MacBook.

On the MacBook, inside the robot program:

    from drive import ModeStore, Shared, Recorder, Watch, run_local
    from client import PolicyClient

    shared = Shared(depth_scale=<the D405's depth scale>)
    # camera thread:   shared.put_picture(colour_bgr, depth_u16)
    # control loop:    shared.put_robot(q_deg, cmd_deg, driver="fable" | "leader" | "local")

    rec = Recorder(shared, "episodes", task_text, rate_hz=30).start()      # around EVERY episode, whoever drives
    ...
    folder = rec.stop(success=True_or_False)
    PolicyClient(url, token).upload_episode(folder)

    if mode.get() == "local":
        out = run_local(task=task_text, client=PolicyClient(url, token), shared=shared, read_q=..., send_cmd=...,
                        judge=<ask Fable: done / continue / takeover>, takeover=<the existing Fable loop>,
                        limits_deg=(low, high), max_speed_deg_s=60)

`run_local` never switches a motor on or off; it limits speed (60 deg/s by default) and keeps commands inside the
joint limits it is given. With no usable answer the arm holds its last command.

The task text must be the same text in recording and in driving: the model knows tasks by their exact text.

## Things to know

- Record at the camera's rate (30 a second) with one camera mode; `train.py` refuses mixed rates or picture sizes.
- Steps where command and arm both stand still are left out of training (otherwise the model learns Fable's
  thinking pauses), except the last half second of each episode.
- The model copies the commands the driver sent, for all seven joints (`train.py --arm-target measured` copies the
  arm's measured path instead). The local model's own steps are never learned from; in an episode where Fable took
  over, only Fable's part is.
- The recorder writes only the first 0.7 s of every standstill (Fable thinks for seconds to minutes), and an episode
  is uploaded as one tar archive.
- An episode judged a failure (`success=false`) is not learned from. Judge every episode.
- The limits for calling Fable come from held-out episodes of the same kind, and only from the held-out answers
  that were right (arm error within `--trust-err-deg`, 2 deg): limits set from all held-out answers also cover the
  wrong ones. If fewer than a fifth of them were right, or with fewer than five episodes (none can be held out), the
  limits come from the training episodes; the report says which it was, and `held_out_trust` in it says how often a
  trusted answer was wrong. `--hold-out <episode>` picks the held-out episodes by name; by default it is every fifth,
  never a task's only episodes.

## How fast one answer is, and what keeps it fast

One question is: pack the two pictures (MacBook), send, unpack + model (PC), answer back. `bench_latency.py` prints
each part. What is done to keep it short:

- One connection stays open for the whole run, and neither side waits to batch small packets (`TCP_NODELAY`).
- The depth picture is shrunk to the model's size before it is sent. The model sees exactly the same numbers
  (nearest-neighbour shrinking commutes with what the PC did before), and the 16-bit PNG is the slowest thing to pack.
- The colour picture is sent small too, but only to a model trained with `train.py --wire-aug`. A model trained on
  stored full-size pictures answers differently when the picture is shrunk before the JPEG step (measured on r0:
  typically 0.6 deg, at single moments over 20 deg), so the client asks the server (`/health`: `img_hw`,
  `small_rgb`) and sends the colour picture full-size unless the loaded model says it was trained for small ones.
- On the PC the model runs as a traced copy at full precision (checked against the plain net at load; about half
  the time per answer), and the picture arithmetic is done on the GPU.
- `ChunkRunner` asks every 0.1 s on the clock (`period_s`; `run_local(ask_every_s=...)`), never twice about the
  same picture. A faster link therefore gives fresher answers, not more of them. Asking much more often is worse:
  the arm then follows only the first row of the newest answer and stalls where a recorded motion starts slowly.
  With the pretend arm of `check_code.py --ask-every`: 0.2 s and 0.1 s reach the goal and close the gripper,
  0.05 s reaches it but never closes the gripper, 0 (every picture) does not leave the start.
- The server prints one summary line per 100 answers instead of one line per answer.

The delay of an answer does not shift the motion: every answer is tied to the moment its picture was taken and the
runner reads the row for "now". A slow answer only means the arm follows a slightly older plan.

Measured on the PC alone (2026-12-18, model r2, real pictures, GPU otherwise idle): pack 4 ms, PC 12 ms (of
which the model 9 ms), 17 ms from picture to answer; before these changes 52 to 61 ms. The link between the two
computers is not in that number: run `bench_latency.py` on the MacBook.

## What has been checked (2026-12-16)

`check_code.py` on the PC (made-up pictures of a red disc, a pretend arm; a check of the programs, not of driving):

- 30 made-up episodes written and read back; 2,752 of 4,950 steps kept (the rest standing still).
- Training: 1,500 steps of 16 in 2.2 minutes (11 steps a second). On 6 held-out episodes the model's answers were
  0.9 deg from the truth over the whole chunk; "do not move" would be 4.45 deg off.
- Server: 177 MB of GPU memory; one answer took 33 ms from the client's side on the same computer (worst of 20:
  48 ms), 28 ms of it in the model. Over Wi-Fi from the MacBook: not measured.
- A fresh layout was trusted (spread 0.55 deg, limit 2.7). A picture of pure noise was flagged, but only just
  (unfamiliarity 0.207, limit 0.178): how well this sign separates real odd scenes from normal ones is not known.
- Wrong token refused, unknown task refused, episode upload (250 files) loads on the other side.
- `run_local` with a pretend arm: reached the pose within 0.75 deg, closed the gripper (command 62, taught 60),
  stopped, asked "Fable" once ("still") and ended on "done"; 4.1 s. Recorded meanwhile at 29.7 steps a second.
- Server switched off: takeover asked for after 1.8 s ("link"). Untrusted answers for 1 s: takeover asked for.

Not checked: anything on the real arm or with real pictures; the MacBook's side on the MacBook; the network
between the two computers; how many real episodes are needed; a full-length training run (20,000 steps of 32:
my estimate is about an hour, not measured). Downloaded for this: torchvision's ResNet-18 ImageNet weights
(45 MB, from download.pytorch.org) into the PC's torch cache.
