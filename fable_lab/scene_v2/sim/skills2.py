"""Scripted primitives for the two-arm robot in scene 2, chained by run_protocol2.py and the web tool.

These are NOT the pictures-only control: each primitive reads where things truly are from the simulator (the
server's private file) and sends the same kind of moves the model in the loop would send (tool-point targets,
gripper, rail, lift) to loop2_server.py. Motion is by inverse kinematics along straight lines, including the last
centimetres. They exist so that a whole experiment can be run from the web tool without a model in the loop.

Each primitive returns {"ok": bool, ...measured outcome from the simulator...}.
"""
from __future__ import annotations

import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE.parent))
sys.path.insert(0, str(HERE.parent / "robot"))
import layout2 as L  # noqa: E402
from layout2 import P  # noqa: E402

MM = 0.001
SQUEEZE = (13.0 - 5.05) / 13.0            # pad faces 5.05 mm from the centre line (tube body radius 5.4 mm): the firm hold
                                          # the lid needs. Lifting the tab pulls the tube UP, away from the pads under its
                                          # rim, so only friction holds it: at 5.25 mm (about 37 N) the tube slid up 1.5 mm
                                          # with the hook and the snap did not let go.
SQUEEZE_CARRY = (13.0 - 5.25) / 13.0      # lighter hold for carrying a tube
GRIP_BELOW_RIM_TOP = P.TUBE_RIM_H * MM + 0.0002 + P.FINGER_PAD_H * MM / 2
S45 = math.sqrt(0.5)
ROT_DOWN = [[0, 1, 0], [1, 0, 0], [0, 0, -1]]                    # tool straight down, closing along x
ROT_TILT = [[0, 1, 0], [S45, 0, S45], [S45, 0, -S45]]            # tilted 45 degrees in from the robot's side, closing along x
ROT_HOOK = [[1, 0, 0], [0, -1, 0], [0, 0, -1]]                   # lid tool straight down, hook lip pointing toward the robot


class Stop(Exception):
    """A move was refused or stopped by the server (guard, joint limit, contact)."""


class Bot:
    def __init__(self, D):
        self.D = Path(D)
        first = json.loads((self.D / "private.jsonl").read_text().splitlines()[0])
        self.stand_origin = np.array(first["stand_origin"])
        L.STAND_ORIGIN = self.stand_origin
        L.ROTOR_YAW_DEG = float(first["rotor_yaw_deg"])
        self.state = json.loads((self.D / "task.json").read_text())["start"]
        self.home = {a: np.array(self.state["arms"][a]["joints"]) for a in "RL"}

    def send(self, moves, cams=(), must=True):
        k = 0
        while (self.D / f"cmd_{k:04d}.json").exists():
            k += 1
        cams = list(cams) or [c for c in os.environ.get("SKILLS_CAMS", "").split(",") if c]      # pictures of every step, for debugging
        (self.D / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "moves", "moves": moves, "cams": list(cams)}))
        out = self.D / f"out_{k:04d}.json"
        t0 = time.time()
        while not out.exists():
            if time.time() - t0 > 1200:
                raise Stop("the simulator did not answer")
            time.sleep(0.2)
        r = json.loads(out.read_text())
        self.state = r["state"]
        bad = [x for x in r["results"] if not x.get("ok")]
        if bad and must:
            raise Stop(bad[0].get("error", "move failed"))
        return bad[0].get("error") if bad else None

    def truth(self):
        return json.loads((self.D / "private.jsonl").read_text().splitlines()[-1])

    def tube(self, name="stand 0"):
        t = self.truth()[name]
        return np.array(t["pos"]), np.array(t["axis"])

    @property
    def X(self):
        return self.state["rail_x"]

    def tool(self, arm):
        return np.array(self.state["arms"][arm]["tool_point"])


def _park(bot, arm, side):
    """An arm out of the way: back to the joint angles it started in (tool high above the bench on its own side, the
    posture in which the two arms are furthest apart). It first rises straight up, so the turn of the joints that
    follows starts clear of whatever it was working at."""
    home = bot.home[arm]
    if np.abs(np.array(bot.state["arms"][arm]["joints"]) - home).max() < 0.02:
        return
    for rise in (0.10, 0.10, 0.10):
        bot.send([{"arm": arm, "d": [0, 0, rise], "speed": 0.06}], must=False)
        if bot.send([{"arm": arm, "q": list(home)}], must=False) is None:
            return
    bot.send([{"arm": arm, "q": list(home)}])


def park_left(bot):
    _park(bot, "L", -1)


def park_right(bot):
    _park(bot, "R", 1)


def stand_at(bot, x, lift=None):
    """Slide along the rail (and set the lift) so that the bench point x is between the two arms."""
    moves = [{"rail": float(np.clip(x, *L.RAIL_X))}]
    if lift is not None:
        moves.append({"lift": float(lift)})
    bot.send(moves)


def _seated_in_stand(bot):
    p, ax = bot.tube()
    seat = L.stand_nest(0) - np.array([0, 0, P.TUBE_LENGTH * MM])
    return {"tube_from_stand_seat_mm": round(float(np.linalg.norm(p - seat)) * 1000, 2),
            "tube_tilt_deg": round(math.degrees(math.acos(float(np.clip(ax[2], -1, 1)))), 2)}


def _tab_dir(bot):
    """Horizontal unit vector from the tube's axis toward its lid's tab (the hinge is on the opposite side)."""
    d = np.array(bot.truth()["stand 0"]["tab"])
    d[2] = 0.0
    return d / np.linalg.norm(d)


def open_tube_lid(bot):
    """Open the snap lid of the tube in the work stand: the right arm holds the tube under its rim, tilted in from
    the hinge side; the left arm's hook comes in from the tab side, lifts the tab until the snap lets go and swings
    the lid back. The tab's direction is read from the simulator (a tube can turn in its nest)."""
    p, ax = bot.tube()
    xt, yt, rim = p[0], p[1], p[2] + P.TUBE_LENGTH * MM
    d = _tab_dir(bot)
    # where to stand on the rail and which posture each arm starts in, so that both tool paths can be followed to
    # the end with the arms apart (kinematics only; see robot/lid_plan.py)
    import lid_plan
    pl = lid_plan.plan(math.degrees(math.atan2(d[1], d[0])), xt, yt, rim)
    if pl is None:
        raise Stop("for the way this tube's tab points, the two arms cannot both reach it without coming close to each other "
                   "(turning the tube first is not built yet)")
    stand_at(bot, pl["X"], lift=1.25)
    park_left(bot)
    c = np.array([xt, yt, 0.0])
    up = np.array([0, 0, 1.0])
    z = S45 * d - S45 * up                          # gripper: down and toward the tab, i.e. coming in over the hinge
    y = np.array([d[1], -d[0], 0.0])                # closing direction, across the lid
    rot_R = np.stack([np.cross(y, z), y, z], axis=1).tolist()
    grip = np.array([xt, yt, rim - GRIP_BELOW_RIM_TOP])
    bot.send([{"arm": "R", "q": pl["qR"]}])                          # above the tube, in the planned posture
    bot.send([{"arm": "R", "to": list(grip - 0.07 * z), "speed": 0.04}, {"arm": "R", "to": list(grip), "speed": 0.015},
              {"grip": SQUEEZE}, {"wait": 0.3}])
    p, ax = bot.tube()                              # again, now that it is held
    xt, yt, rim = p[0], p[1], p[2] + P.TUBE_LENGTH * MM
    d = _tab_dir(bot)
    c = np.array([xt, yt, rim])
    yh, zh = -d, -up                                # lid tool straight down, hook lip pointing back at the tube
    rot_L = np.stack([np.cross(yh, zh), yh, zh], axis=1).tolist()
    hinge, r = c - d * P.LID_HINGE_X * MM, 0.0182
    bot.send([{"arm": "L", "q": pl["qL"]}])                          # hook 12 cm above the tab, in the planned posture
    bot.send([{"arm": "L", "point": "hook", "to": list(c + 0.030 * d + 0.12 * up), "rot": rot_L, "speed": 0.02}])   # trim to where the tube is now
    bot.send([{"arm": "L", "point": "hook", "to": list(c + 0.030 * d + 0.06 * up), "speed": 0.04},
              {"arm": "L", "point": "hook", "to": list(c + 0.030 * d + 0.0003 * up), "speed": 0.02},
              {"arm": "L", "point": "hook", "to": list(c + 0.010 * d + 0.0003 * up), "speed": 0.005},      # lip 7 to 13 mm out: under the tab, clear of the rim
              {"arm": "L", "point": "hook", "d": [0, 0, 0.004], "speed": 0.003}, {"wait": 0.3}])
    if bot.truth()["stand_lid_latched"]:
        raise Stop("the hook lifted but the lid's snap did not let go")
    bot.send([{"arm": "L", "point": "hook", "to": list(hinge + r * (math.cos(math.radians(a)) * d + math.sin(math.radians(a)) * up)), "speed": 0.01}
              for a in (25, 45, 65, 85, 105)] + [{"wait": 0.4}])
    bot.send([{"arm": "L", "point": "hook", "d": list(0.04 * d + 0.08 * up), "speed": 0.03}])
    park_left(bot)
    bot.send([{"grip": 0.0}, {"wait": 0.6}, {"arm": "R", "d": [0, 0, 0.04], "speed": 0.02}, {"wait": 0.3}])
    bot.send([{"arm": "R", "d": list(-0.04 * d + 0.08 * up), "speed": 0.04}, {"wait": 0.5}], must=False)
    t = bot.truth()
    out = {"lid_open_deg": t["stand_lid_open_deg"], "lid_released": not t["stand_lid_latched"],
           "tab_direction_deg": round(math.degrees(math.atan2(d[1], d[0])), 1), **_seated_in_stand(bot)}
    out["ok"] = bool(out["lid_open_deg"] > 60 and out["tube_from_stand_seat_mm"] < 2.0 and out["tube_tilt_deg"] < 5.0)
    return out


def free_rotor_bores():
    """Rotor positions without a tube, as built by scene2.build_bench."""
    return [i for i in range(P.ROTOR_N) if i not in (3, 4, 9, 15, 16, 21)]


def load_rotor(bot, bore=None):
    """Take the tube from the work stand and put it into an empty rotor position on the far side of the rotor."""
    p, ax0 = bot.tube()
    xt, yt, rim = p[0], p[1], p[2] + P.TUBE_LENGTH * MM
    if bore is None:        # the empty position that points most squarely away from the robot, with both neighbours empty
        free = free_rotor_bores()
        cand = [i for i in free if (i - 1) % P.ROTOR_N in free and (i + 1) % P.ROTOR_N in free] or free
        bore = max(cand, key=lambda i: L.rotor_bore(i)[0][1])
    e, ax, xr = L.rotor_bore(bore)
    seat = e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM
    stand_at(bot, xt - 0.28, lift=1.25)
    park_left(bot)
    grip = np.array([xt, yt, rim - GRIP_BELOW_RIM_TOP])
    bot.send([{"arm": "R", "to": list(grip + (0, 0, 0.08)), "rot": ROT_DOWN, "joints": True}, {"arm": "R", "to": list(grip), "speed": 0.02},
              {"grip": SQUEEZE_CARRY}, {"wait": 0.3}, {"arm": "R", "d": [0, 0, 0.30], "speed": 0.06}])
    stand_at(bot, e[0] - 0.30, lift=1.40)
    release = e + (0.0065 - 0.0002 - P.FINGER_PAD_H * MM / 2) * ax        # rim underside 6.5 mm above its seat
    err = "no orientation tried"
    for sgn in (-1.0, 1.0):
        y = sgn * xr
        zt = -ax
        rot = np.stack([np.cross(y, zt), y, zt], axis=1).tolist()
        err = bot.send([{"arm": "R", "to": list(release + 0.17 * ax), "rot": rot, "joints": True}], must=False)
        if err is None:
            break
    if err is not None:
        raise Stop("could not bring the tube above the bore: " + err)
    bot.send([{"arm": "R", "to": list(release + 0.03 * ax), "speed": 0.04}, {"arm": "R", "to": list(release), "speed": 0.008},
              {"grip": 0.0}, {"wait": 0.8}, {"arm": "R", "to": list(release + 0.06 * ax), "speed": 0.03},
              {"arm": "R", "to": list(release + 0.20 * ax), "speed": 0.06}, {"wait": 0.5}])
    p, a = bot.tube()
    out = {"bore": bore, "tip_from_seat_mm": round(float(np.linalg.norm(p - seat)) * 1000, 2),
           "axis_error_deg": round(math.degrees(math.acos(float(np.clip(a @ ax, -1, 1)))), 2)}
    out["ok"] = bool(out["tip_from_seat_mm"] < 0.6 and out["axis_error_deg"] < 1.5)
    return out


# lid tool straight down for pipetting: the suction cup 34 mm toward the robot from the nozzle, the hook 125 mm to the
# left of that. Tips are taken from the right end of the row, so neither is ever over the tip rack or the work stand.
ROT_PIP = [[0, -1, 0], [-1, 0, 0], [0, 0, -1]]


def _left_over(bot, x):
    """Stand so that the bench point x is in front of the left arm, with the right arm parked."""
    park_right(bot)                 # before the robot slides: the right arm may still be down at the stand
    stand_at(bot, x + 0.22, lift=1.25)


def attach_tip(bot):
    """Push the pipette's nozzle into the next unused tip in the rack and lift it out."""
    used = bot.truth()["pipette"]["tips_used"]
    k = next((i for i in reversed(range(L.N_TIPS)) if f"A{i + 1}" not in used), None)
    if k is None:
        raise Stop("no unused tip left in the rack")
    top = L.tip_slot(k)
    _left_over(bot, top[0])
    bot.send([{"arm": "L", "point": "nozzle", "to": list(top + (0, 0, 0.05)), "rot": ROT_PIP, "joints": True},
              {"arm": "L", "point": "nozzle", "to": list(top + (0, 0, 0.004)), "speed": 0.02},
              {"arm": "L", "point": "nozzle", "to": list(top - (0, 0, 0.0048)), "speed": 0.005}, {"wait": 0.3},
              {"arm": "L", "point": "nozzle", "to": list(top + (0, 0, 0.09)), "speed": 0.03}, {"wait": 0.2}])
    pr = bot.truth()["pipette"]
    lifted = bot.truth()["tips"].get(f"A{k + 1}", [0, 0, 0])[2] - (top[2] - L.TIP_LENGTH)
    return {"tip": pr["tip"], "lifted_mm": round(lifted * 1000, 1), "ok": bool(pr["tip"] == f"A{k + 1}" and lifted > 0.08)}


def _container(bot, name):
    """(rim-top centre, tip-of-tube z) of a liquid container, from the simulator."""
    if name == "sample tube":
        p, ax = bot.tube()
        return p + ax * P.TUBE_LENGTH * MM, p[2]
    top = L.stand_nest(1)
    return top, top[2] - P.TUBE_LENGTH * MM


def aspirate(bot, ul=100.0, source="reagent tube"):
    """Draw ul from a tube: tip in from above, end 3 mm under where the surface will be, draw, lift out."""
    import liquids
    rim, z0 = _container(bot, source)
    before = bot.truth()["pipette"]
    vol = before["containers_ul"][source]
    if vol < ul + 20:
        raise Stop(f"only {vol:.0f} uL in the {source}")
    prof = liquids.Profile(L.tube_inner_profile())
    end_z = max(z0 + prof.height(vol - ul) - 0.003, z0 + 0.004)
    _left_over(bot, rim[0])
    bot.send([{"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] + 0.03], "rot": ROT_PIP, "joints": True},
              {"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] - 0.004], "speed": 0.02},
              {"arm": "L", "point": "tip", "to": [rim[0], rim[1], end_z], "speed": 0.01},
              {"pipette": before["in_tip_ul"] + ul}, {"wait": 0.3},
              {"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] + 0.05], "speed": 0.03}])
    after = bot.truth()["pipette"]
    got = after["in_tip_ul"] - before["in_tip_ul"]
    return {"drawn_ul": round(got, 1), "asked_ul": ul, "left_in_source_ul": after["containers_ul"][source], "ok": bool(abs(got - ul) < 1.0)}


def dispense(bot, target="sample tube"):
    """Push everything in the tip out into a tube, tip end 10 mm below its rim."""
    if target == "sample tube" and bot.truth()["stand_lid_open_deg"] < 60:
        raise Stop("the sample tube's lid is closed")
    rim, _ = _container(bot, target)
    before = bot.truth()["pipette"]
    _left_over(bot, rim[0])
    bot.send([{"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] + 0.03], "rot": ROT_PIP, "joints": True},
              {"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] - 0.010], "speed": 0.015},
              {"pipette": 0.0}, {"wait": 0.3},
              {"arm": "L", "point": "tip", "to": [rim[0], rim[1], rim[2] + 0.05], "speed": 0.03}])
    after = bot.truth()["pipette"]
    gained = after["containers_ul"][target] - before["containers_ul"][target]
    out = {"given_ul": round(before["in_tip_ul"] - after["in_tip_ul"], 1), "target_gained_ul": round(gained, 1), "left_in_tip_ul": after["in_tip_ul"]}
    out["ok"] = bool(abs(gained - before["in_tip_ul"]) < 1.0 and after["in_tip_ul"] < 0.5)
    if target == "sample tube":
        out.update(_seated_in_stand(bot))
        out["ok"] = bool(out["ok"] and out["tube_tilt_deg"] < 5.0)
    return out


def eject_tip(bot):
    """Carry the tip over the waste bin and push it off with the ejector fork."""
    tipname = bot.truth()["pipette"]["tip"]
    if tipname is None:
        raise Stop("no tip on the pipette")
    bx, by = L.WASTE_BIN_XY
    _left_over(bot, bx)
    bot.send([{"arm": "L", "point": "tip", "to": [bx, by, L.BENCH_TOP + 0.10], "rot": ROT_PIP, "joints": True},
              {"eject": 1.0}, {"wait": 1.0}, {"eject": 0.0}])
    t = bot.truth()
    pos = t["tips"][tipname]
    in_bin = abs(pos[0] - bx) < 0.045 and abs(pos[1] - by) < 0.045 and pos[2] < L.BENCH_TOP + 0.07
    return {"tip": tipname, "tip_off": t["pipette"]["tip"] is None, "tip_position": [round(v, 3) for v in pos], "in_bin": bool(in_bin),
            "ok": bool(t["pipette"]["tip"] is None and in_bin)}


PRIMITIVES = {"open_tube_lid": open_tube_lid, "load_rotor": load_rotor, "attach_tip": attach_tip, "aspirate": aspirate,
              "dispense": dispense, "eject_tip": eject_tip}
