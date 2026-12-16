"""Shared pieces for the real arms: Seeed reBot Arm B601-DM follower and Star Arm 102 leader.

Numbers (CAN ids, motor models, joint limits, directions, leader ranges) are the maker's, taken from
  github.com/Seeed-Projects/lerobot-robot-seeed-b601           (config_seeed_b601_dm_follower.py)
  github.com/Seeed-Projects/lerobot-teleoperator-rebot-arm-102 (config_rebot_arm_102_leader.py)
so a leader pose maps to the same follower pose as with the maker's lerobot-teleoperate.
"""
import ctypes
import sys
import time

from serial.tools import list_ports

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
ARM_JOINTS = JOINTS[:6]

# follower: Damiao motors behind the Damiao USB-to-CAN board (USB 2E88:4603, serial, 921600 baud)
FOLLOWER_USB = (0x2E88, 0x4603)
FOLLOWER_BAUD = 921600
FOLLOWER_CAN = {"shoulder_pan": (0x01, 0x11), "shoulder_lift": (0x02, 0x12), "elbow_flex": (0x03, 0x13),
                "wrist_flex": (0x04, 0x14), "wrist_yaw": (0x05, 0x15), "wrist_roll": (0x06, 0x16),
                "gripper": (0x07, 0x17)}
FOLLOWER_MODEL = {"shoulder_pan": "4340P", "shoulder_lift": "4340P", "elbow_flex": "4340P",
                  "wrist_flex": "4310", "wrist_yaw": "4310", "wrist_roll": "4310", "gripper": "4310"}
FOLLOWER_LIMIT_DEG = {"shoulder_pan": (-145.0, 145.0), "shoulder_lift": (-170.0, 0.0), "elbow_flex": (-200.0, 0.0),
                      "wrist_flex": (-80.0, 90.0), "wrist_yaw": (-90.0, 90.0), "wrist_roll": (-130.0, 130.0),
                      "gripper": (-270.0, 0.0)}
# follower motor angle = leader angle * direction (the gripper motor turns 6x the leader's trigger angle)
DIRECTION = {"shoulder_pan": -1.0, "shoulder_lift": -1.0, "elbow_flex": 1.0, "wrist_flex": 1.0,
             "wrist_yaw": 1.0, "wrist_roll": -1.0, "gripper": -6.0}
GRIPPER_TORQUE_RATIO = 0.1          # share of full current the gripper may use (maker's value)
GRIPPER_VLIM_RAD_S = 2.618          # 150 deg/s (maker's value)

# leader: Fashion Star servos behind a CH340 serial adapter (USB 1A86:7523), 1,000,000 baud
LEADER_USB = (0x1A86, 0x7523)
LEADER_BAUD = 1_000_000
LEADER_ID = {name: i for i, name in enumerate(JOINTS)}
LEADER_RANGE_DEG = {"shoulder_pan": (-150.0, 150.0), "shoulder_lift": (-1.0, 170.0), "elbow_flex": (-200.0, 1.0),
                    "wrist_flex": (-80.0, 90.0), "wrist_yaw": (-90.0, 90.0), "wrist_roll": (-130.0, 130.0),
                    "gripper": (0.0, 270.0)}

DM_STATUS = {0: "disabled", 1: "enabled", 8: "over-voltage", 9: "under-voltage", 0xA: "over-current",
             0xB: "driver over-temperature", 0xC: "coil over-temperature", 0xD: "communication lost",
             0xE: "overload"}


def find_port(usb, what):
    hits = [p.device for p in list_ports.comports() if (p.vid, p.pid) == usb]
    if not hits:
        sys.exit(f"{what}: no USB device {usb[0]:04X}:{usb[1]:04X} found. Is it plugged in?")
    return hits[0]


def leader_unwrap(name, raw_deg):
    """Leader servo angle (may carry whole turns) -> angle inside the joint's own range, in degrees."""
    lo, hi = LEADER_RANGE_DEG[name]
    centre = 0.5 * (lo + hi)
    x = (raw_deg - centre + 180.0) % 360.0 - 180.0 + centre
    return lo if x < lo else hi if x > hi else x


def leader_to_follower(name, raw_deg):
    """Leader servo angle -> follower motor target in degrees, inside the follower's joint limits."""
    y = leader_unwrap(name, raw_deg) * DIRECTION[name]
    lo, hi = FOLLOWER_LIMIT_DEG[name]
    return lo if y < lo else hi if y > hi else y


def open_follower_bus(port, wait_s=40.0):
    """Open the CAN adapter's serial port, waiting if Windows has not released it yet.

    After a script that used this port ends, Windows keeps the port for exactly 30 s on about half the
    runs (measured 2026-12-15, whichever way the port is closed; the script's work is finished by then).
    A start inside that time gets "Access is denied", so wait for it instead of failing.
    """
    from motorbridge import Controller
    t_end = time.perf_counter() + wait_s
    told = False
    while True:
        try:
            return Controller.from_dm_serial(port, FOLLOWER_BAUD)
        except Exception as e:
            if "denied" not in str(e).lower() or time.perf_counter() > t_end:
                raise
            if not told:
                print(f"{port} is still held by the last run (Windows keeps it up to 30 s). Waiting...", flush=True)
                told = True
            time.sleep(1.0)


def open_follower(port=None):
    """Open the CAN adapter and register the seven motors. Sends nothing to the motors."""
    port = port or find_port(FOLLOWER_USB, "follower")
    bus = open_follower_bus(port)
    motors = {n: bus.add_damiao_motor(FOLLOWER_CAN[n][0], FOLLOWER_CAN[n][1], FOLLOWER_MODEL[n]) for n in JOINTS}
    return bus, motors, port


def read_follower(bus, motors, timeout_s=0.6, max_age_s=0.15):
    """Ask every motor for its state (a read; nothing moves). Returns {joint: MotorState}, missing ones absent."""
    t_end = time.perf_counter() + timeout_s
    states = {}
    while time.perf_counter() < t_end and len(states) < len(motors):
        for n, m in motors.items():
            if n not in states:
                m.request_feedback()
        time.sleep(0.01)
        try:
            bus.poll_feedback_once()
        except Exception:
            pass
        for n, m in motors.items():
            snap = m.get_state_snapshot()
            if snap is not None and snap.feedback_age_s < max_age_s:
                states[n] = snap.state
    return states


def close_follower(bus, motors):
    for m in motors.values():
        try:
            m.close()
        except Exception:
            pass
    # close_bus() releases the serial port; Controller.close() (the library's free call) is left out
    # because it blocks for the same 30 s that Windows sometimes takes to release this port.
    try:
        bus.close_bus()
    except Exception:
        pass


_STUCK_PORT_HELPER = r"""
import os, sys, threading
port, secs = sys.argv[1], float(sys.argv[2])
done = threading.Event()
def starter_finished():
    sys.stdin.buffer.read()          # returns when the starter closes its end of the pipe, or dies
    done.set()
threading.Thread(target=starter_finished, daemon=True).start()
if not done.wait(secs):
    print(f"\nleader: Windows has not opened {port} after {secs:.0f} s: the port is stuck (known problem, see the README).\n"
          f"  No motor has been switched on. Unplug the leader's USB cable, plug it back in, wait 5 s,\n"
          f"  then run the command again. This window stays frozen until the cable is unplugged.", flush=True)
os._exit(0)
"""


def open_leader(port=None, stuck_after_s=5.0):
    """Open the leader's serial port and check that all seven servos answer.

    Opening this port sometimes blocks inside Windows for minutes (README, "Known problem"). The open
    happens inside the maker's native library, so this process cannot time it out or even print while
    it waits. A small helper process therefore watches from outside and tells the user what to do if
    the open has not finished after stuck_after_s. Callers open the leader before any motor is enabled.
    """
    import subprocess
    from motorbridge_smart_servo import FashionStarServo
    port = port or find_port(LEADER_USB, "leader")
    print(f"leader: opening {port}", flush=True)
    helper = None
    try:
        helper = subprocess.Popen([sys.executable, "-c", _STUCK_PORT_HELPER, port, str(stuck_after_s)],
                                  stdin=subprocess.PIPE)
    except OSError:
        pass                                    # no helper: the line above still shows where it stopped
    try:
        bus = FashionStarServo(port, baudrate=LEADER_BAUD)
    finally:
        if helper is not None:
            try:
                helper.stdin.close()
            except OSError:
                pass
    missing = [n for n in JOINTS if not bus.ping(LEADER_ID[n])]
    if missing:
        bus.close()
        sys.exit(f"leader on {port}: no answer from {missing}. Is its 12 V supply on?")
    return bus, port


def read_leader(bus):
    """One request for all seven servos (about 3.6 ms). Returns ({joint: raw degrees}, True), or (None, False)
    if a servo has no value yet.

    The library's `reliable` flag is deliberately not used: on the real leader it is False on almost every
    read while the arm is at rest and True while it moves (teleop log 2026-12-15 18:46: 141 of 145 reads a
    second flagged at rest, 0 to 10 while moving), so it does not mean the link failed. The maker's own
    driver ignores it too and takes angle_deg, which the library keeps at the last good value.
    """
    mon = bus.sync_monitor(list(LEADER_ID.values()))
    out = {}
    for n, i in LEADER_ID.items():
        m = mon.get(i)
        if m is None:
            return None, False
        out[n] = m.angle_deg
    return out, True


def raise_process_priority():
    """Windows: high priority and 1 ms timer, so the loop is not held up by other programs."""
    if sys.platform != "win32":
        return
    try:
        k32 = ctypes.windll.kernel32
        k32.SetPriorityClass(k32.GetCurrentProcess(), 0x00000080)   # HIGH_PRIORITY_CLASS
        ctypes.windll.winmm.timeBeginPeriod(1)
    except Exception:
        pass


def run_and_exit(main):
    """Run main(), then end the program at once.

    On about half the runs Windows takes 30 s to release the follower's serial port when the program
    ends (measured 2026-12-15). The script has already switched the motors off by then, so this only
    delays the prompt coming back; ending the process directly keeps Python's own shutdown out of it.
    """
    import os
    import traceback
    code = 0
    try:
        main()
    except SystemExit as e:
        if isinstance(e.code, int):
            code = e.code
        elif e.code is not None:
            print(e.code, file=sys.stderr)
            code = 1
    except KeyboardInterrupt:
        print("stopped by Ctrl+C", file=sys.stderr)
        code = 130
    except BaseException:
        traceback.print_exc()
        code = 1
    finally:
        try:
            sys.stdout.flush()
            sys.stderr.flush()
        finally:
            os._exit(code)
