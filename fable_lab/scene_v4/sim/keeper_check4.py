"""KEEPER'S CHECK, not a result: drives a running loop4_server.py episode with a fixed sequence that READS THE PRIVATE
GROUND TRUTH, to check the mechanism (does the plug fit when it is lined up, does it refuse when it is not, what
forces act, does the arm's push estimate agree with the contact forces). Nothing here may be used by a driver.

    python keeper_check4.py <episode dir> [--side_mm 0] [--up_mm 0] [--yaw_deg 0] [--max_push 20]

--side_mm / --up_mm / --yaw_deg put the plug deliberately off the socket's axis before pushing.
"""
from __future__ import annotations

import argparse
import json
import math
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
import layout4 as L4  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("dir")
ap.add_argument("--side_mm", type=float, default=0.0)
ap.add_argument("--up_mm", type=float, default=0.0)
ap.add_argument("--yaw_deg", type=float, default=0.0)
ap.add_argument("--max_push", type=float, default=20.0)
ap.add_argument("--grip_mm", type=float, default=15.8)
a = ap.parse_args()
D = Path(a.dir)
PRIV = D.parent / "_private" / (D.name + ".jsonl")
DESK = 0.90


def send(cmd):
    k = len(list(D.glob("cmd_*.json")))
    (D / f"cmd_{k:04d}.json").write_text(json.dumps(cmd))
    out = D / f"out_{k:04d}.json"
    while not out.exists():
        time.sleep(0.2)
    time.sleep(0.1)
    r = json.loads(out.read_text())
    for res in r["results"]:
        if not res.get("ok"):
            print("   !!", res.get("error"))
    return r


def truth():
    rows = [json.loads(l) for l in PRIV.read_text().splitlines()]
    T_s = np.array(rows[0]["socket_pose"])
    t = rows[-1]
    x, z = np.array(t["plug_x"]), np.array(t["plug_z"])
    T_p = np.eye(4)
    T_p[:3, 0], T_p[:3, 1], T_p[:3, 2], T_p[:3, 3] = x, np.cross(z, x), z, t["plug_pos"]
    return T_s, T_p, t


def tool(r):
    T = np.eye(4)
    T[:3, :3] = np.array(r["state"]["arm"]["tool_axes_columns"])
    T[:3, 3] = r["state"]["arm"]["tool_point"]
    return T


def report(tag, r):
    _, _, t = truth()
    s = r["state"]
    print(f"{tag}: depth {t['depth_mm']} mm, side {t['tip_side_mm']}, height {t['tip_height_mm']}, axis {t['axis_error_deg']} deg | "
          f"jaws {s['gripper']['between_jaw_faces_mm']} (cmd {s['gripper']['commanded_mm']}) push {s['gripper']['finger_push_N']} | "
          f"arm push {s['arm']['push_at_tool_N']}", flush=True)


T_s, T_p, _ = truth()
xh = T_p[:3, 0]
# gripper straight down over the middle of the moulded grip, closing across it, tool x along the plug's axis
z = np.array([0.0, 0.0, -1.0])
for sgn in (1.0, -1.0):
    x = sgn * np.array([xh[0], xh[1], 0.0])
    x /= np.linalg.norm(x)
    R = np.stack([x, np.cross(z, x), z], axis=1)
    g = T_p[:3, 3] - xh * L4.OVERMOULD_MM[0] / 2 * L4.MM
    r = send({"op": "moves", "moves": [{"grip_mm": 30}, {"to": [g[0], g[1], DESK + 0.05], "rot": R.tolist(), "joints": True}]})
    if r["results"][-1]["ok"]:
        break
r = send({"op": "moves", "moves": [{"to": [g[0], g[1], DESK + 0.006], "speed": 0.01}, {"grip_mm": 17.0}, {"grip_mm": a.grip_mm}]})
report("gripped", r)
r = send({"op": "moves", "moves": [{"d": [0, 0, 0.02], "speed": 0.01}]})
report("lifted 20 mm", r)

# where the plug sits in the gripper now, and the tool pose that puts the plug on the socket's axis, 6 mm short
T_s, T_p, _ = truth()
G = np.linalg.inv(tool(r)) @ T_p
ya = math.radians(a.yaw_deg)
Rz = np.array([[math.cos(ya), -math.sin(ya), 0], [math.sin(ya), math.cos(ya), 0], [0, 0, 1.0]])


def tool_for(depth_mm):
    """Tool pose for the plug's shell tip to be depth_mm into the socket (negative: in front of it)."""
    Tp = np.eye(4)
    Tp[:3, :3] = T_s[:3, :3] @ Rz @ np.diag([-1.0, -1.0, 1.0])
    tip = T_s[:3, 3] + T_s[:3, :3] @ np.array([-depth_mm * L4.MM, a.side_mm * L4.MM, a.up_mm * L4.MM])
    Tp[:3, 3] = tip - Tp[:3, 0] * L4.SHELL_LEN_MM * L4.MM
    return Tp @ np.linalg.inv(G)


Tt = tool_for(-6.0)
r = send({"op": "moves", "moves": [{"to": [Tt[0, 3], Tt[1, 3], Tt[2, 3] + 0.03], "rot": Tt[:3, :3].tolist(), "speed": 0.03},
                                   {"to": Tt[:3, 3].tolist(), "speed": 0.01}]})
report("in front of the socket", r)
for depth in (0.0, 3.0, 6.0, 9.0, 10.0, 10.8):
    Tt = tool_for(depth)
    r = send({"op": "moves", "moves": [{"to": Tt[:3, 3].tolist(), "speed": 0.003, "max_push_N": a.max_push}, {"wait": 0.5}]})
    report(f"commanded depth {depth}", r)
    if not r["results"][0]["ok"]:
        break
r = send({"op": "moves", "moves": [{"grip_mm": 30}, {"wait": 1.0}]})
report("let go", r)
r = send({"op": "moves", "moves": [{"d": [0, 0, 0.05], "speed": 0.02}, {"wait": 2.0}]})
report("gripper away", r)
