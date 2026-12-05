"""KEEPER'S CHECK, not a driver: is the incubator task physically possible for arm L, and do the door catch, the latch
and the hinge friction behave as layout5 says? This program KNOWS where the incubator's parts are (from layout5) and
reads the private record; it must never be used to drive an episode that counts, and nothing a driver gets may come
from it. Start the server on task "incubator" first, then:

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/keeper_incubator.py <episode dir>
"""
from __future__ import annotations

import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import layout5 as L5  # noqa: E402

D = Path(sys.argv[1])
PRIV = D.parent / "_private" / (D.name + ".jsonl")
I, TOP = L5.INC, L5.BENCH_TOP
BASE = np.array([*L5.ARMS["L"]["xy"], TOP])


def send(moves):
    k = 0
    while (D / f"cmd_{k:04d}.json").exists():
        k += 1
    (D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "moves", "moves": moves}))
    out = D / f"out_{k:04d}.json"
    while not out.exists():
        time.sleep(0.3)
    time.sleep(0.2)
    r = json.loads(out.read_text())
    bad = [x for x in r["results"] if not x.get("ok")]
    t = json.loads(PRIV.read_text().splitlines()[-1])
    a = r["state"]["arms"]["L"]
    print(f"k={k} {'FAILED: ' + bad[0].get('error', '') if bad else 'ok'} | tool {a['tool_point']} push {a['gripper']['finger_push_N']} jaws {a['gripper']['between_jaw_faces_mm']} "
          f"behind {np.round(a['joints_behind_their_commands_rad'], 3).tolist()} | truth {t['incubator']} events {[e['event'] for e in t.get('events', [])]}", flush=True)
    return r, t, bad


def level(p, y_up=None):
    """Tool orientation: level, pointing from arm L's axis at p; jaws closing sideways (y_up None) or up-down (y_up +-1)."""
    z = np.array([p[0] - BASE[0], p[1] - BASE[1], 0.0])
    z /= np.linalg.norm(z)
    if y_up is None:
        x = np.array([0.0, 0.0, -1.0])
        y = np.cross(z, x)
    else:
        y = np.array([0.0, 0.0, float(y_up)])
        x = np.cross(y, z)
    return np.stack([x, y, z], axis=1).tolist()


def main():
    fd = I["front_y"] - I["door_gap"]
    hx, by = I["x0"] + I["handle_from_left"], fd - I["door_t"] - I["handle_standoff"]
    hz = TOP + sum(I["handle_z"]) / 2
    hinge = np.array([I["x1"], fd])
    v = np.array([hx, by]) - hinge
    Rh, phi0 = float(np.linalg.norm(v)), math.atan2(v[1], v[0])

    def bar(theta_deg):
        a = phi0 + math.radians(theta_deg)
        return [float(hinge[0] + Rh * math.cos(a)), float(hinge[1] + Rh * math.sin(a)), hz]

    DEEP = 0.014                                          # the tool point goes this far past the bar's middle, so that the fingers reach round it

    def past(p):
        z = np.array([p[0] - BASE[0], p[1] - BASE[1]])
        z = z / np.linalg.norm(z) * DEEP
        return [p[0] + float(z[0]), p[1] + float(z[1]), p[2]]

    if "--knob" not in sys.argv:                          # part 1: the outer door (start the server plainly)
        p0 = bar(0.0)
        pre = [p0[0], p0[1] - 0.09, hz]
        send([{"arm": "L", "to": pre, "rot": level(p0), "joints": True}, {"arm": "L", "grip_mm": 50}])
        send([{"arm": "L", "to": past(p0), "rot": level(p0), "speed": 0.03}, {"arm": "L", "grip_mm": 25}])
        for th in range(5, 86, 5):
            p = bar(th)
            r, t, bad = send([{"arm": "L", "to": past(p), "rot": level(p), "speed": 0.03}])
            if bad:
                break
        r, t, bad = send([{"arm": "L", "grip_mm": 55}, {"wait": 1.0}])
        print("OUTER DOOR after letting go:", t["incubator"], flush=True)
        k = 0
        while (D / f"cmd_{k:04d}.json").exists():
            k += 1
        (D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "quit"}))
        return
    # part 2 (--knob): start the server with TWOARM_KEEPER_DOOR=90, so that the outer door is already open
    # the latch knob
    gy = I["front_y"] + I["glass_inset"]
    kx = I["x0"] + I["wall"] + 0.002 + I["knob_from_left"]
    kz = TOP + I["knob_z"]
    kp = [kx, gy - I["knob_len"] + 0.007, kz]
    pre = [kx, kp[1] - 0.10, kz]
    send([{"arm": "L", "to": pre, "rot": level(kp), "joints": True}, {"arm": "L", "grip_mm": 30}])
    send([{"arm": "L", "to": kp, "rot": level(kp), "speed": 0.02}, {"arm": "L", "grip_mm": 9}])
    for _ in range(3):
        r, t, bad = send([{"arm": "L", "turn_tool": [0, 0, -math.pi / 6], "d": [0, 0, 0], "speed": 0.02}])
        if bad:
            break
    print("KNOB after the turn:", t["incubator"], flush=True)
    ghinge = np.array([I["x1"] - I["wall"] - 0.002, gy])
    v = np.array(kp[:2]) - ghinge
    Rk, ph = float(np.linalg.norm(v)), math.atan2(v[1], v[0])
    yup = float(np.sign(np.array(r["state"]["arms"]["L"]["tool_axes_columns"])[2, 1]) or 1.0)
    for th in range(5, 56, 5):
        a = ph + math.radians(th)
        p = [float(ghinge[0] + Rk * math.cos(a)), float(ghinge[1] + Rk * math.sin(a)), kz]
        r, t, bad = send([{"arm": "L", "to": p, "rot": level(p, yup), "speed": 0.02}])
        if bad:
            break
    r, t, bad = send([{"arm": "L", "grip_mm": 40}, {"arm": "L", "d": [0, 0, -0.06], "frame": "tool", "speed": 0.03}, {"wait": 1.0}])
    print("GLASS DOOR after letting go:", t["incubator"], flush=True)
    k = 0
    while (D / f"cmd_{k:04d}.json").exists():
        k += 1
    (D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "quit"}))


if __name__ == "__main__":
    main()
