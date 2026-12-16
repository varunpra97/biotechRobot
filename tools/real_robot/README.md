# Real arms: reBot Arm B601-DM follower, Star Arm 102 leader, RealSense D405

Windows scripts for the real hardware. Run them from the top folder of this repository with the
`.venv-robot` Python (set up below). They use the maker's own motor and servo libraries directly, with the
maker's joint limits and directions; the maker's LeRobot path only runs on Linux.

## Setting up on a computer (Windows, Python 3.12)

```powershell
git clone https://github.com/varunpra97/biotechRobot.git
cd biotechRobot
py -3.12 -m venv .venv-robot
.venv-robot\Scripts\python.exe -m pip install -r tools\real_robot\requirements.txt
.venv-robot\Scripts\Activate.ps1
python tools\real_robot\usb_hub_info.py
python tools\real_robot\check_devices.py
```

- The leader's adapter needs the CH340 driver from wch.cn (version 3.9.2024.9 was in use); Windows Update
  usually installs it. The follower's adapter and the camera need no driver.
- Plug the hub that carries the arms and the camera into a USB 3 socket (usually blue). `usb_hub_info.py`
  shows whether it is: the camera must show `link: super, 5 Gbit/s (USB 3)`.
- `check_devices.py` must end with `follower motors 7/7, leader servos 7/7, cameras 1`. It switches
  nothing on. The zero positions are stored inside the motors and servos, so they come with the arms.
- Then `python tools\real_robot\teleop.py --watch --seconds 10` (motors off, camera window opens), and
  after that the real run: `python tools\real_robot\teleop.py --max-speed 180 --vlim 4`.

## State on 2026-12-15, for whoever picks this up

Works on the real hardware (one Windows PC, all three devices on one USB 3 hub):

- All 7 follower motors and all 7 leader servos answer; both arms had their zero set before 2026-12-15.
- `gripper_test.py`: the gripper opens and closes (user confirmed).
- `teleop.py --max-speed 180 --vlim 4`: the follower copies the leader at 143 to 145 cycles a second
  (leader read 3.6 ms, follower send 3.3 ms, slowest cycle about 8 ms). Runs of 205 s (18:46) and 49 s
  (20:33) ended only on Ctrl+C.
- The camera window (colour | depth) at 848x480, 30 a second, opened by teleop.

Open:

- Follower lag behind the commanded position. 20:33 run: median 0.3 degrees over the run, but up to
  37.5 degrees during fast moves (18 of 49 seconds above 5 degrees). `--max-speed 180 --vlim 4` are
  cautious settings; the maker's own speed limit is 32 rad/s. Not tuned yet. Low latency is the user's
  main requirement for this script.
- The leader-port hang (below) has not come back since the hub was moved to a USB 3 socket, but that is
  12 test opens and two real runs, not proof.
- The simulation in this repository and the printed D405 bracket were made for the B601-RS arm. The real
  arm is the B601-DM: opposite joint signs, Damiao motors, 24 V. The bracket's fit on the DM gripper is
  unchecked.
- The kit has no emergency-stop module. Stopping is Ctrl+C (fold to zero, motors off) or the 24 V supply.

Rule used so far when an assistant runs these scripts: read-only checks are fine without asking; anything
that switches the six arm joints on, or writes a zero, is asked about first, because the assistant cannot
see the arm.

| Device | How the PC sees it | Speed |
| --- | --- | --- |
| Follower, reBot Arm B601-DM (Damiao motors 1 to 7, 24 V) | Damiao USB-to-CAN board, USB `2E88:4603`, a COM port | 921600 baud |
| Leader, Star Arm 102 (Fashion Star servos 0 to 6, 12 V) | CH340 adapter, USB `1A86:7523`, a COM port | 1,000,000 baud |
| Camera, Intel RealSense D405 | RealSense device | USB 3 port needed for full modes |

The scripts find the COM ports by USB id, so the port numbers do not matter.

## Order of use

1. `check_devices.py`: reads all three devices. Nothing is switched on or moved.
2. `calibrate.py show`: prints both arms' angles. Nothing is written.
3. `calibrate.py follower` and `calibrate.py leader`: store the zero pose (you move the arm by hand,
   then type `zero`). Same steps as the maker's `lerobot-calibrate`; the zero-pose pictures are in the
   Seeed course, chapter 11: https://wiki.seeedstudio.com/robotics/rebot_physical_ai_course_chapter_11/
4. `teleop.py --watch`: prints where the leader wants the follower, motors off. Move each leader joint a
   little and check that the "leader wants" number moves the right way.
5. `teleop.py`: the follower copies the leader. Ctrl+C folds the follower back to zero and switches off.

```powershell
.venv-robot\Scripts\python.exe tools\real_robot\check_devices.py
.venv-robot\Scripts\python.exe tools\real_robot\calibrate.py show
.venv-robot\Scripts\python.exe tools\real_robot\teleop.py --watch
.venv-robot\Scripts\python.exe tools\real_robot\teleop.py
```

## Known behaviour: the follower's port is held for 30 s

On about half the runs Windows takes exactly 30 s to release the follower's COM port after a script ends
(measured 2026-12-15, whichever way the port is closed). The script's work is finished and the motors are
already off by then; only the prompt comes back late. A script started inside that time says it is
waiting for the port and then carries on. Two programs cannot use the port at once.

## Known problem: opening the leader's port can hang (likely fixed 2026-12-15)

Opening the leader's COM port (CH340 adapter) sometimes blocks for minutes, with the maker's library and
with pyserial alike, and a process stuck there holds the port until the cable is replugged. It happened
with the D405 plugged into the same USB hub as the two arm adapters (as a failed device "Port Reset
Failed" from 2026-12-14 22:04, and again at 18:55 with the camera enumerated normally). With the camera
off that hub, leader-follower ran for 3.5 minutes without trouble. Not proven, but keep the camera on its
own USB 3 port on the PC.

Fourth case, 2026-12-15 20:21: the leader's cable was replugged at 20:20:38, teleop started 54 s later and
stuck opening the port. The camera had been a failed device ("Port Reset Failed", enumeration failed) on
port 2 of that hub since 18:58:41.

What Windows reports about the hub (read 2026-12-15 20:24, hub driver queries only):

- The arms' hub (USB 05E3:0610, 4 ports, port 1 free) can run at USB 3, but it is plugged into a USB 2-only
  socket on the PC (root hub port 21, no USB 3 companion). So everything on it, the camera included,
  shares its USB 2 side.
- The PC has free USB 3 sockets (type A: four on one controller, two on the other; plus two type C).
- A second USB 3 hub (keyboard, mouse receiver, game controller) runs at USB 3 and has a free port.

Done 2026-12-15 20:26: the user moved the arms' hub's own cable to a USB 3 socket on the PC. The camera
now talks over the hub's separate USB 3 wires (link USB 3.2, 848x480 at 30) and no longer shares the
USB 2 side with the two arm adapters. The leader's port became COM6 (scripts find it by USB id). Checked
right after, motors off: the leader's port opened 12 times out of 12 in about 45 ms (6 with the camera
idle, 6 with it streaming), 278 leader reads a second with the slowest 4.0 ms, and `teleop.py --watch`
ran twice with the camera window open. Twelve opens is a short test for a fault that came and went, so
treat the hang as likely fixed, not proven fixed. Keep the hub in a USB 3 socket.

`open_leader` prints `leader: opening COMx` and starts a small helper process; if the open has not
finished after 5 s the helper tells the user to replug the leader's cable. (The open happens inside the
maker's native library, so the script itself cannot time it out.)

What looked like "the leader stopped answering" was a misreading: the servo library's `reliable` flag is
False on almost every read while the leader is at rest, and the first version of `teleop.py` ended the run
on it. `read_leader` no longer uses that flag.

## Camera window

`teleop.py` starts `camera_view.py` (colour | depth, distance under the mouse pointer) as its own program
at lower priority; `--no-camera` leaves it out. Run alone: `python tools\real_robot\camera_view.py`.
With the hub in a USB 3 socket the D405 gives 848x480 at 30 and the window draws 26 to 28 pictures a
second (measured 2026-12-15). On a USB 2 link it gave 640x480 at about 23.
`teleop.py --watch --seconds N` is the motors-off check of both arms plus the camera window.

## Files

- `gripper_test.py`: switches on the gripper motor only, turns it 60 degrees in the opening direction and
  back, switches it off. `--read-only` just reads it. Ran on the real arm on 2026-12-15.
- `rebot_dm_common.py`: ports, CAN ids, joint limits, directions and the leader-to-follower mapping
  (the maker's numbers).
- `dm_adapter_probe_damiao.py`: raw read-only probe of the CAN adapter, for when a motor does not answer.
- `usb_hub_info.py`: read-only report of every USB hub and port (socket type, link speed, failed devices).
- `requirements.txt`: the exact library versions in use.
- Every teleop run is logged to `data/real_robot/teleop_logs/` (not in the repository).
- The maker's LeRobot drivers (MIT licence, Linux only) are where the numbers in `rebot_dm_common.py` come
  from; they are not copied here:
  https://github.com/Seeed-Projects/lerobot-robot-seeed-b601 (commit 0da1a1a, `config_seeed_b601_dm_follower.py`)
  and https://github.com/Seeed-Projects/lerobot-teleoperator-rebot-arm-102 (commit 8514914,
  `config_rebot_arm_102_leader.py`).

## Libraries in `.venv-robot`

`motorbridge` 0.6.1 and `motorbridge-smart-servo` 0.0.4 (MIT, the maker's motor and servo libraries),
`pyserial` 3.5, `pyrealsense2` 2.59.2, `numpy` 2.5.5, `opencv-python` 5.1.0.95 (camera window). Python 3.12.10.
