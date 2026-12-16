"""Open and close the follower's gripper, and nothing else.

    .venv-robot\\Scripts\\python.exe tools\\real_robot\\gripper_test.py            # open and close 3 times
    .venv-robot\\Scripts\\python.exe tools\\real_robot\\gripper_test.py --cycles 1 --step 60
    .venv-robot\\Scripts\\python.exe tools\\real_robot\\gripper_test.py --read-only

Only motor 7 (the gripper) is registered, so no other motor is addressed or switched on.
The zero of the gripper may not be set yet, so every move is measured from where the gripper is now:
it turns --step degrees of the motor one way (opening is the negative direction), comes back, and
if the first direction is blocked (the gripper is already at that end) it tries the other way.
It then repeats the direction that worked until --cycles open-and-close moves are done.
The motor runs in force-limited position mode at the maker's 10 % current, so a blocked jaw only stalls.
The motor is switched off again at the end, whatever happens.
"""
import argparse
import math
import sys
import time

import rebot_dm_common as c

RAD = math.pi / 180.0
DEG = 180.0 / math.pi
NAME = "gripper"


def read(bus, motor, timeout_s=0.6):
    st = c.read_follower(bus, {NAME: motor}, timeout_s=timeout_s)
    return st.get(NAME)


def move(bus, motor, start_deg, goal_deg, speed_deg_s, ratio, label):
    """Walk the command from start to goal at speed, then wait 0.6 s. Returns (last state, largest |torque|)."""
    dist = goal_deg - start_deg
    t_move = abs(dist) / speed_deg_s
    t0 = time.perf_counter()
    peak, last, next_print = 0.0, None, 0.0
    while True:
        t = time.perf_counter() - t0
        frac = min(1.0, t / t_move) if t_move > 0 else 1.0
        cmd = start_deg + dist * frac
        motor.send_force_pos(cmd * RAD, c.GRIPPER_VLIM_RAD_S, ratio)
        time.sleep(0.004)
        try:
            bus.poll_feedback_once()
        except Exception:
            pass
        snap = motor.get_state_snapshot()
        if snap is not None:
            if snap.feedback_age_s > 0.5:
                raise RuntimeError("gripper motor stopped answering")
            last = snap.state
            peak = max(peak, abs(last.torq))
            if last.status_code >= 8:
                raise RuntimeError(f"motor reports '{c.DM_STATUS.get(last.status_code, hex(last.status_code))}'")
            if t >= next_print:
                print(f"  {label:9s} t={t:4.1f}s  command {cmd:8.2f}  motor {last.pos * DEG:8.2f} deg  "
                      f"torque {last.torq:+.3f} N.m", flush=True)
                next_print += 0.25
        if t >= t_move + 0.6:
            return last, peak


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--read-only", action="store_true", help="only read the gripper motor, switch nothing on")
    p.add_argument("--step", type=float, default=120.0, help="how far to turn the motor, degrees (full travel is 270)")
    p.add_argument("--cycles", type=int, default=3, help="how many times to open and close")
    p.add_argument("--speed", type=float, default=90.0, help="degrees per second")
    p.add_argument("--ratio", type=float, default=c.GRIPPER_TORQUE_RATIO, help="share of full current, 0..1")
    p.add_argument("--port", default=None)
    a = p.parse_args()
    if not (0.0 < a.step <= 250.0 and 0.0 < a.speed <= 150.0 and 0.0 < a.ratio <= 0.2 and 1 <= a.cycles <= 20):
        sys.exit("keep --step <= 250, --speed <= 150, --ratio <= 0.2 and --cycles 1..20 for this test")

    from motorbridge import Mode
    port = a.port or c.find_port(c.FOLLOWER_USB, "follower")
    bus = c.open_follower_bus(port)
    can_id, master_id = c.FOLLOWER_CAN[NAME]
    motor = bus.add_damiao_motor(can_id, master_id, c.FOLLOWER_MODEL[NAME])
    enabled = False
    try:
        s = read(bus, motor, 1.5)
        if s is None:
            sys.exit(f"gripper motor (CAN id {can_id}) on {port}: no answer. Is the 24 V supply on?")
        start = s.pos * DEG
        print(f"gripper motor on {port}: {start:.2f} deg, {c.DM_STATUS.get(s.status_code, hex(s.status_code))}, "
              f"{max(s.t_mos, s.t_rotor):.0f} C", flush=True)
        if s.status_code >= 8:
            sys.exit("the motor reports a fault; not moving it")
        if a.read_only:
            return

        bus.disable_all()
        for attempt in range(10):
            try:
                motor.ensure_mode(Mode.FORCE_POS)
                break
            except Exception:
                if attempt == 9:
                    raise
                time.sleep(0.05)
        motor.send_force_pos(start * RAD, 0.5, a.ratio)
        time.sleep(0.005)
        motor.enable()
        enabled = True
        time.sleep(0.005)
        motor.send_force_pos(start * RAD, 0.5, a.ratio)
        time.sleep(0.2)
        s = read(bus, motor)
        if s is None or s.status_code != 1:
            raise RuntimeError("the motor did not switch on")
        print(f"motor on, holding at {s.pos * DEG:.2f} deg", flush=True)

        results = []
        done = 0
        for sign, word in ((-1.0, "open"), (+1.0, "close")):
            while done < a.cycles:
                goal = start + sign * a.step
                print(f"cycle {done + 1} of {a.cycles}: turning {a.step:.0f} deg in the {word} direction "
                      f"({'negative' if sign < 0 else 'positive'})", flush=True)
                s, peak = move(bus, motor, start, goal, a.speed, a.ratio, word)
                moved = s.pos * DEG - start
                print(f"  reached {s.pos * DEG:.2f} deg: moved {moved:+.2f} of {sign * a.step:+.2f} deg, "
                      f"largest torque {peak:.3f} N.m", flush=True)
                print("coming back to the start", flush=True)
                s2, _ = move(bus, motor, s.pos * DEG, start, a.speed, a.ratio, "back")
                back_err = s2.pos * DEG - start
                print(f"  back at {s2.pos * DEG:.2f} deg (off by {back_err:+.2f})", flush=True)
                results.append((word, moved, sign * a.step, back_err))
                if abs(moved) < 0.8 * a.step:
                    break
                done += 1
            if done >= a.cycles:
                break
            print(f"  that direction was blocked after {abs(moved):.1f} deg (the gripper is at that end, or "
                  f"something is in the way), trying the other", flush=True)

        for i, (w, m, g, e) in enumerate(results, 1):
            print(f"RESULT move {i} ({w}): turned {m:+.1f} of {g:+.1f} deg, came back within {e:+.1f} deg", flush=True)
        print(("GRIPPER MOTOR WORKS: " if done >= a.cycles else "GRIPPER DID NOT COMPLETE: ")
              + f"{done} of {a.cycles} open-and-close moves finished", flush=True)
    finally:
        if enabled or not a.read_only:
            try:
                bus.disable_all()
                print("gripper motor off (Windows can take up to 30 s to give the prompt back)", flush=True)
            except Exception as e:
                print(f"could not switch the motor off: {e!r}. Cut the 24 V supply.", flush=True)
        c.close_follower(bus, {NAME: motor})


if __name__ == "__main__":
    c.run_and_exit(main)
