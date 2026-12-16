"""Set the zero position of the follower (reBot Arm B601-DM) or the leader (Star Arm 102).

  .venv-robot\\Scripts\\python.exe tools\\real_robot\\calibrate.py follower
  .venv-robot\\Scripts\\python.exe tools\\real_robot\\calibrate.py leader
  .venv-robot\\Scripts\\python.exe tools\\real_robot\\calibrate.py show        (only prints both arms' angles)

This does what the maker's `lerobot-calibrate` does (Seeed course chapter 11), which only runs on Linux:
  follower: motors off, you put the arm in the zero pose by hand (folded, gripper fully closed), then every
            motor stores its present position as zero;
  leader:   servos unlocked, you put it in its zero pose (folded, trigger closed), then every servo stores
            its present position as its origin.
Zero-pose pictures: https://wiki.seeedstudio.com/robotics/rebot_physical_ai_course_chapter_11/
Nothing is driven by a motor in this script; the zero is written only after you type "zero".
"""
import sys
import time

import rebot_dm_common as c


def confirm(arm):
    print(f"\nPut the {arm} in its zero pose now and hold it still.")
    return input('Type "zero" and press ENTER to store this pose as zero (anything else cancels): ').strip().lower() == "zero"


def show_follower(bus, motors):
    st = c.read_follower(bus, motors)
    for n in c.JOINTS:
        if n in st:
            s = st[n]
            lo, hi = c.FOLLOWER_LIMIT_DEG[n]
            deg = s.pos * 57.29578
            flag = "" if lo - 10 <= deg <= hi + 10 else "   <-- outside the joint's range: zero is not set"
            print(f"  follower {n:14s} {deg:9.2f} deg   {c.DM_STATUS.get(s.status_code, hex(s.status_code))}{flag}")
        else:
            print(f"  follower {n:14s} NO ANSWER")
    return st


def show_leader(bus):
    raw, _ = c.read_leader(bus)
    for n in c.JOINTS:
        print(f"  leader   {n:14s} raw {raw[n]:9.2f} deg   in range {c.leader_unwrap(n, raw[n]):8.2f}"
              f"   -> follower target {c.leader_to_follower(n, raw[n]):8.2f}")
    return raw


def follower():
    bus, motors, port = c.open_follower()
    try:
        print(f"follower on {port}")
        st = show_follower(bus, motors)
        if len(st) < len(c.JOINTS):
            sys.exit("Not every follower motor answers, so the zero is NOT written. Check the 24 V supply and the "
                     "cable chain from motor to motor (each powered motor shows a light).")
        bus.disable_all()            # motors off so the arm can be moved by hand (as the maker's script does)
        print("Motors are off. The arm can be moved by hand; support it, it will not hold itself.")
        if not confirm("follower"):
            print("cancelled, nothing written")
            return
        for n in c.JOINTS:
            motors[n].set_zero_position()
            time.sleep(0.1)
        time.sleep(0.3)
        print("zero stored. Readback (should all be near 0):")
        show_follower(bus, motors)
    finally:
        c.close_follower(bus, motors)


def leader():
    bus, port = c.open_leader()
    try:
        print(f"leader on {port}")
        show_leader(bus)
        for i in c.LEADER_ID.values():
            bus.unlock(i)
            time.sleep(0.01)
        if not confirm("leader"):
            print("cancelled, nothing written")
            return
        for i in c.LEADER_ID.values():
            bus.set_origin_point(i)
            time.sleep(0.05)
        time.sleep(0.3)
        print("origin stored. Readback (should all be near 0):")
        show_leader(bus)
    finally:
        bus.close()


def show():
    bus, motors, port = c.open_follower()
    try:
        print(f"follower on {port}")
        show_follower(bus, motors)
    finally:
        c.close_follower(bus, motors)
    lb, lport = c.open_leader()
    try:
        print(f"leader on {lport}")
        show_leader(lb)
    finally:
        lb.close()


if __name__ == "__main__":
    what = sys.argv[1] if len(sys.argv) > 1 else ""
    c.run_and_exit({"follower": follower, "leader": leader, "show": show}.get(what, lambda: sys.exit(__doc__)))
