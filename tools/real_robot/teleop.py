"""Leader-follower: the Star Arm 102 leader is read and the reBot Arm B601-DM follower copies it.

  .venv-robot\\Scripts\\python.exe tools\\real_robot\\teleop.py            follow the leader
  .venv-robot\\Scripts\\python.exe tools\\real_robot\\teleop.py --watch    print both arms, motors stay off

Built for low delay:
  * all seven leader servos are read with ONE request (about 3.6 ms), and the seven follower commands go
    out straight after it; the loop never sleeps, so it runs as fast as the two links allow;
  * no smoothing filter (a filter is delay); the follower's own state comes back with each command, so no
    extra request is spent on it;
  * the process runs at high priority, with Python's garbage collector off during the loop;
  * the status line prints once a second, never inside the fast path.
  * the leader not answering never ends the run: the follower holds, the status line says so, and after a
    gap over 0.25 s the follower catches up at the gentle start speed. The servo library's "reliable"
    flag is not used (it is False whenever the leader is at rest; see read_leader).
    Everything printed also goes to data/real_robot/teleop_logs/.
  * the wrist camera window (camera_view.py) is started as its own program at lower priority.

What it does, in order:
  1. finds both arms by their USB ids and checks that all 7 servos and all 7 motors answer;
  2. shows where the follower is and where the leader wants it, and waits for ENTER;
  3. switches the motors on holding their present position (nothing jumps);
  4. walks the follower slowly to the leader's pose (--align-speed, default 30 deg/s), then follows directly;
  5. on Ctrl+C or any fault: folds the follower back to its zero pose slowly, then switches the motors off.
     Ctrl+C a second time skips the folding and switches the motors off at once: THE ARM WILL DROP.

Both arms must have their zero set first (tools/real_robot/calibrate.py). Keep clear of the follower's reach
and keep a hand on the power switch for the first runs.
"""
import argparse
import gc
import math
import sys
import time

import rebot_dm_common as c

RAD = math.pi / 180.0
DEG = 180.0 / math.pi
PARK_STAGES = (("shoulder_pan", "wrist_flex", "wrist_yaw", "wrist_roll"), ("shoulder_lift", "elbow_flex"))


def parse():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--watch", action="store_true", help="only print both arms; the motors stay off")
    p.add_argument("--yes", action="store_true", help="do not wait for ENTER before switching the motors on")
    p.add_argument("--align-speed", type=float, default=30.0, help="deg/s while walking to the leader's pose at start")
    p.add_argument("--max-speed", type=float, default=360.0,
                   help="deg/s ceiling on the commanded joint motion while following (guards against a bad reading)")
    p.add_argument("--vlim", type=float, default=6.0, help="rad/s speed limit given to the arm motors")
    p.add_argument("--park-speed", type=float, default=25.0, help="deg/s when folding back to zero at the end")
    p.add_argument("--no-park", action="store_true", help="at the end hold still and wait for ENTER instead of folding")
    p.add_argument("--follower-port", default=None)
    p.add_argument("--leader-port", default=None)
    p.add_argument("--quiet", action="store_true", help="no status line each second")
    p.add_argument("--no-camera", action="store_true",
                   help="do not open the wrist camera window (colour and depth) next to the run")
    p.add_argument("--rate", type=float, default=0.0,
                   help="cap on loop cycles per second; 0 = as fast as the two arms answer (about 145)")
    p.add_argument("--seconds", type=float, default=0.0,
                   help="stop by itself after this many seconds (fold to zero, motors off); 0 = run until Ctrl+C")
    return p.parse_args()


class Follower:
    def __init__(self, port):
        self.bus, self.motors, self.port = c.open_follower(port)
        self.enabled = False

    def read_deg(self):
        st = c.read_follower(self.bus, self.motors)
        missing = [n for n in c.JOINTS if n not in st]
        if missing:
            raise RuntimeError(f"follower motors not answering: {missing}")
        return {n: st[n].pos * DEG for n in c.JOINTS}, st

    def send(self, cmd_deg, vlim):
        m = self.motors
        for n in c.ARM_JOINTS:
            m[n].send_pos_vel(cmd_deg[n] * RAD, vlim)
        m["gripper"].send_force_pos(cmd_deg["gripper"] * RAD, c.GRIPPER_VLIM_RAD_S, c.GRIPPER_TORQUE_RATIO)

    def enable_holding(self, hold_deg):
        """Motors on, each one told to stay where it is before and after it is switched on."""
        from motorbridge import Mode
        self.bus.disable_all()
        for n in c.JOINTS:
            mode = Mode.FORCE_POS if n == "gripper" else Mode.POS_VEL
            for attempt in range(10):
                try:
                    self.motors[n].ensure_mode(mode)
                    break
                except Exception:
                    if attempt == 9:
                        raise
                    time.sleep(0.01)
        self.enabled = True              # from here on a failure must end in off()
        for n in c.JOINTS:
            for step in ("before", "enable", "after"):
                if step == "enable":
                    self.motors[n].enable()
                elif n == "gripper":
                    self.motors[n].send_force_pos(hold_deg[n] * RAD, 0.5, c.GRIPPER_TORQUE_RATIO)
                else:
                    self.motors[n].send_pos_vel(hold_deg[n] * RAD, 0.5)
                time.sleep(0.005)

    def poll(self):
        try:
            self.bus.poll_feedback_once()
        except Exception:
            pass

    def off(self):
        try:
            self.bus.disable_all()
        finally:
            self.enabled = False

    def close(self):
        c.close_follower(self.bus, self.motors)


def health(fol):
    """Look at the state the motors sent back. Returns (fault text or None, worst error deg, hottest C, present deg)."""
    worst_t, present = 0.0, {}
    for n in c.JOINTS:
        snap = fol.motors[n].get_state_snapshot()
        if snap is None or snap.feedback_age_s > 0.5:
            return f"{n}: no state from the motor for over 0.5 s", 0.0, worst_t, present
        s = snap.state
        if s.status_code != 1:
            return f"{n}: motor reports '{c.DM_STATUS.get(s.status_code, hex(s.status_code))}'", 0.0, worst_t, present
        worst_t = max(worst_t, s.t_mos, s.t_rotor)
        present[n] = s.pos * DEG
    if worst_t > 100.0:
        return f"motor temperature {worst_t:.0f} C is above 100 C", 0.0, worst_t, present
    return None, 0.0, worst_t, present


def step_toward(cmd, target, max_step, names):
    done = True
    for n in names:
        d = target[n] - cmd[n]
        if d > max_step:
            cmd[n] += max_step
            done = False
        elif d < -max_step:
            cmd[n] -= max_step
            done = False
        else:
            cmd[n] = target[n]
    return done


def park(fol, cmd, speed, vlim):
    """Fold back to zero the maker's way: first pan and wrist, then shoulder and elbow. Gripper stays as it is."""
    print("\nfolding the follower back to its zero pose (Ctrl+C again = motors off NOW, the arm will drop)", flush=True)
    for stage in PARK_STAGES:
        target = dict(cmd)
        for n in stage:
            target[n] = 0.0
        last = time.perf_counter()
        while True:
            now = time.perf_counter()
            done = step_toward(cmd, target, speed * (now - last), stage)
            last = now
            fol.send(cmd, vlim)
            fol.poll()
            if done:
                break
            time.sleep(0.01)
    t_end = time.perf_counter() + 1.5            # let it settle on the last command
    while time.perf_counter() < t_end:
        fol.send(cmd, vlim)
        fol.poll()
        time.sleep(0.02)


def table(present, target):
    print(f"  {'joint':14s} {'follower now':>13s} {'leader wants':>13s} {'difference':>11s}   (degrees at the follower motor)")
    for n in c.JOINTS:
        print(f"  {n:14s} {present[n]:13.1f} {target[n]:13.1f} {target[n] - present[n]:11.1f}")


def watch(fol, leader, seconds=0.0):
    print("watching only, motors stay off. Ctrl+C to stop.")
    t_stop = time.perf_counter() + seconds if seconds > 0.0 else float("inf")
    try:
        while time.perf_counter() < t_stop:
            present, _ = fol.read_deg()
            raw, _ = c.read_leader(leader)
            target = {n: c.leader_to_follower(n, raw[n]) for n in c.JOINTS}
            print()
            table(present, target)
            time.sleep(0.5)
    except KeyboardInterrupt:
        pass


class Tee:
    """Everything printed also goes to a log file, so a run can be read afterwards."""
    def __init__(self, *streams):
        self.streams = streams

    def write(self, text):
        for st in self.streams:
            try:
                st.write(text)
            except Exception:
                pass
        return len(text)

    def flush(self):
        for st in self.streams:
            try:
                st.flush()
            except Exception:
                pass


def start_log():
    import os
    try:
        folder = os.path.join(os.path.dirname(os.path.abspath(__file__)), "..", "..", "data", "real_robot", "teleop_logs")
        folder = os.path.normpath(folder)
        os.makedirs(folder, exist_ok=True)
        path = os.path.join(folder, time.strftime("teleop_%Y%m%d_%H%M%S.log"))
        f = open(path, "w", buffering=1, encoding="utf-8")
        f.write("command: " + " ".join(sys.argv) + "\n")
        sys.stdout = Tee(sys.stdout, f)
        return path
    except Exception:
        return None


def start_camera_window():
    """The wrist camera window runs as its own program at lower priority, so it cannot slow the loop."""
    import os
    import subprocess
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), "camera_view.py")
    try:
        flags = getattr(subprocess, "BELOW_NORMAL_PRIORITY_CLASS", 0)
        return subprocess.Popen([sys.executable, "-u", script, "--child"], stdin=subprocess.PIPE, creationflags=flags)
    except Exception as e:
        print(f"camera window not started: {e!r}", flush=True)
        return None


def stop_camera_window(proc):
    if proc is None:
        return
    try:
        proc.stdin.close()                    # the window program closes when this pipe closes
    except Exception:
        pass
    try:
        proc.wait(timeout=3.0)
    except Exception:
        try:
            proc.terminate()
        except Exception:
            pass


def main():
    a = parse()
    log = start_log()
    leader, lport = c.open_leader(a.leader_port)
    try:
        leader.set_loss_threshold(0)     # missed replies are reported by the loop, never raised by the library
    except Exception:
        pass
    fol = Follower(a.follower_port)
    print(f"leader on {lport}, follower on {fol.port}" + (f"   (log: {log})" if log else ""))
    cam = None if a.no_camera else start_camera_window()
    try:
        if a.watch:
            watch(fol, leader, a.seconds)
            return
        present, states = fol.read_deg()
        raw, fresh = c.read_leader(leader)
        if raw is None:
            sys.exit("leader gave no reading")
        target = {n: c.leader_to_follower(n, raw[n]) for n in c.JOINTS}
        table(present, target)
        bad = [n for n in c.JOINTS
               if not c.FOLLOWER_LIMIT_DEG[n][0] - 10.0 <= present[n] <= c.FOLLOWER_LIMIT_DEG[n][1] + 10.0]
        if bad:
            sys.exit(f"follower joints {bad} read outside their range, so the follower's zero is not set. "
                     "Run tools\\real_robot\\calibrate.py follower first.")
        faulty = [f"{n}: {c.DM_STATUS.get(s.status_code, hex(s.status_code))}"
                  for n, s in states.items() if s.status_code >= 8]
        if faulty:
            sys.exit(f"follower motors report a fault: {faulty}. Power the arm off and on, then try again.")
        if not a.yes:
            input("\nArea around the follower clear? ENTER switches the motors on and walks it to the leader's pose "
                  "(Ctrl+C cancels) ")
        run(a, fol, leader, present)
    finally:
        if fol.enabled:
            fol.off()
        fol.close()
        leader.close()
        stop_camera_window(cam)


def run(a, fol, leader, present):
    c.raise_process_priority()
    cmd = dict(present)
    fol.enable_holding(cmd)
    reason = "stopped by Ctrl+C"
    aligned = False
    n_cyc = 0
    t_read = t_send = t_max = 0.0
    try:
        gc.disable()
        last = t_stat = t_begin = time.perf_counter()
        period = 1.0 / a.rate if a.rate > 0.0 else 0.0
        t_bad = None                    # when the current run of missed leader replies began
        n_bad = 0                       # cycles since the last status line with a missed leader reply
        leader_err = ""
        while True:
            t0 = time.perf_counter()
            if a.seconds > 0.0 and t0 - t_begin >= a.seconds:
                reason = f"the {a.seconds:.0f} s time limit was reached"
                break
            try:
                raw, fresh = c.read_leader(leader)                 # one request, all seven servos
            except Exception as e:                                 # the leader not answering never ends the run
                raw, fresh, leader_err = None, False, repr(e)[:80]
            t1 = time.perf_counter()
            dt = t0 - last
            last = t0
            if raw is None or not fresh:
                n_bad += 1
                if t_bad is None:
                    t_bad = t0
            else:
                if t_bad is not None and t0 - t_bad > 0.25 and aligned:
                    aligned = False     # the leader may have moved while unread: catch up at the gentle speed
                    print(f"leader answers again after {t0 - t_bad:.2f} s: catching up gently", flush=True)
                t_bad = None
            if raw is None:
                # nothing usable from the leader: the follower holds where it is until the leader is back
                fol.send(cmd, a.vlim)
            else:
                # a servo that missed this cycle keeps its last angle (the library holds it), the others follow
                target = {n: c.leader_to_follower(n, raw[n]) for n in c.JOINTS}
                if aligned:
                    step_toward(cmd, target, a.max_speed * dt, c.ARM_JOINTS)
                    cmd["gripper"] = target["gripper"]
                    fol.send(cmd, a.vlim)
                else:
                    d1 = step_toward(cmd, target, a.align_speed * dt, c.ARM_JOINTS)
                    d2 = step_toward(cmd, target, 3.0 * a.align_speed * dt, ("gripper",))
                    fol.send(cmd, min(a.vlim, 2.0 * a.align_speed * RAD))
                    if d1 and d2 and t_bad is None:
                        aligned = True
                        print("aligned with the leader: following directly now", flush=True)
            t2 = time.perf_counter()
            fol.poll()
            n_cyc += 1
            t_read += t1 - t0
            t_send += t2 - t1
            t_max = max(t_max, t2 - t0)
            if t2 - t_stat >= 1.0:
                fault, _, hot, pres = health(fol)
                if fault:
                    reason = fault
                    break
                if not a.quiet or n_bad:
                    err = max(abs(cmd[n] - pres[n]) for n in c.ARM_JOINTS)
                    line = (f"{n_cyc / (t2 - t_stat):5.0f} Hz | leader read {1e3 * t_read / n_cyc:4.1f} ms | "
                            f"follower send {1e3 * t_send / n_cyc:4.1f} ms | slowest cycle {1e3 * t_max:5.1f} ms | "
                            f"largest lag {err:5.1f} deg | hottest motor {hot:3.0f} C"
                            + ("" if aligned else " | aligning"))
                    if n_bad:
                        line += f" | leader gave no reading on {n_bad} of {n_cyc} cycles"
                        if t_bad is not None and t2 - t_bad > 1.0:
                            line += (f", no full answer for {t2 - t_bad:.0f} s: "
                                     + ("follower holding" if raw is None else "silent joints hold, the rest follow")
                                     + (f" ({leader_err})" if leader_err else ""))
                    print(line, flush=True)
                n_cyc = n_bad = 0
                t_read = t_send = t_max = 0.0
                leader_err = ""
                t_stat = time.perf_counter()
            if period:
                left = period - (time.perf_counter() - t0)
                if left > 0.0:
                    time.sleep(left)
    except KeyboardInterrupt:
        pass
    except Exception as e:                                         # any surprise ends in a controlled stop
        reason = f"error: {e!r}"
    finally:
        gc.enable()
    print(f"\nstopping: {reason}", flush=True)
    try:
        if a.no_park:
            print("holding still. Support the arm, then press ENTER to switch the motors off.", flush=True)
            import threading
            released = threading.Event()
            threading.Thread(target=lambda: (input(), released.set()), daemon=True).start()
            while not released.is_set():
                fol.send(cmd, a.vlim)
                fol.poll()
                time.sleep(0.02)
        else:
            park(fol, cmd, a.park_speed, min(a.vlim, 2.0 * a.park_speed * RAD))
    except KeyboardInterrupt:
        print("second Ctrl+C: motors off now", flush=True)
    finally:
        fol.off()
        print("motors off (Windows can take up to 30 s to give the prompt back)", flush=True)


if __name__ == "__main__":
    c.run_and_exit(main)
