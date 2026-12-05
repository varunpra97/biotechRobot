"""The flask-tilting recipe for the two-arm robot: data/twoarm/tilt_flask/skills.md (what Fable's driver arrived at
with the two wrist cameras, CHECKED once) written as a program. The small model says where the controller's handle
and the flask's body are in a picture; the rest is measurement by depth, the stated sizes, moves and checks. See
recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_tilt.py <episode dir>

Arm R takes the pipette controller out of its stand (as in recipe_transfer.py). Arm L's camera first checks that the
pipette is where arm R's own joints put it. Arm L takes the lying flask straight down across its width, squares it to
the line between the arms, and turns it 54 degrees neck-up so that the medium runs to the base. Arm R brings the
pipette in along its own axis through the middle of the neck to the bottom corner by the base, draws, and comes out the
same way; arm L lays the flask down again. Arm L's camera measures the mouth before the pipette goes in, watches the
pipette at the mouth at every stop, and reads how far the pink column stands in the pipette.

From the driver's notes, not from task.json: the poses of both arms (all on the line between the arms), the flask's
mouth at s 96.8, h 18.4 and the bore's middle at s 87.15, h 15.7 of the flask (s from the base's outer face, h from the
bottom's outer face), the aim s 3, h 4, where the pipette's tip is from arm R's tool point for that grip, the speeds.
New here (the driver's flask lay nearly straight): a flask lying turned is taken with the jaws turned to it and
squared to the line by turning the wrist back while it hangs level.
"""
from __future__ import annotations

import cv2
import numpy as np

import recipe5_base as B
import recipe_transfer as T
import recipe_uncap as U
from recipe5_base import MM, NeedTeacher, geom, pl, rl, tilted_rot
from recipe_incubator import circle_fixed

TILT = 54.24                                       # degrees neck-up
PITCH = 2.12                                       # arm R's tool below level while the pipette is in the flask
TIP2 = np.array([-0.2205, -0.0011, -0.2494])       # tool point -> tip's end with arm R pointing along -x pitched 2 degrees (measured by the driver)
L_HOLD_X, L_CARRY_Z = -0.0995, 0.95                # where arm L holds the flask level before tilting (straight down, on the line).
# Height: with its gripper straight down arm L's camera stands 108 mm toward arm R and 104 mm above the tool point, right
# under the parked pipette's tip (z 1.123). At the driver's 0.97 the camera's housing passed it by about 2 cm, and in
# local_02, with the flask lying 11 mm nearer arm R, it brushed the tip. 0.95 leaves 4 cm.
L_TILT = np.array([-0.1201, 0.42, 1.0403])         # arm L's tool point with the flask tilted
GRIP_SH = (31.2, 10.0)                             # where arm L's tool point is in the flask (s, h), mm
MOUTH_SH, BORE_SH, AIM_SH = (96.8, 18.4), (87.15, 15.7), (3.0, 4.0)
R_CHECK, R_PARK = np.array([0.0897, 0.42, 1.3047]), np.array([0.2484, 0.42, 1.375])
L_CHECK = np.array([-0.1315, 0.42, 1.15])
LINE_Y = 0.42


def tip_off(pitch_deg):
    """Tool point -> the tip's end, arm R pointing along -x pitched down by pitch_deg; and the pipette's axis from the tip upward."""
    a = np.radians(pitch_deg - 2.0)                                       # more pitch swings the tip down and toward arm R, about the tool point
    c, s = np.cos(a), np.sin(a)
    off = np.array([c * TIP2[0] - s * TIP2[2], TIP2[1], s * TIP2[0] + c * TIP2[2]])
    lean = np.radians(30.0 - pitch_deg)
    return off, np.array([np.sin(lean), 0.0, np.cos(lean)])


class Tilt(T.Transfer):
    PHASES = ["survey", "take_controller", "flask", "pipette_check", "take_flask", "tilt", "insert", "draw", "withdraw"]

    def __init__(self, D):
        B.Run.__init__(self, D)                                             # (this task's sizes have no bottle)
        self.handle_w = self.dims["controller"]["handle_width_thin_side"] * MM
        f = self.dims["flask"]
        self.body_len, self.width, self.height, self.shoulder = f["body_length"] * MM, f["width"] * MM, f["height_lying"] * MM, f["shoulder_length"] * MM
        self.neck_od = f["neck_outer_diameter"] * MM
        pp = self.dims["pipette"]
        self.pip_r, self.tip_r, self.tip_len = pp["body_outer_diameter"] * MM / 2, pp["tip_end_diameter"] * MM / 2, pp["tip_length"]
        t = np.radians(TILT)
        self.s_hat, self.h_hat = np.array([np.cos(t), 0, np.sin(t)]), np.array([-np.sin(t), 0, np.cos(t)])
        n = np.radians(TILT + f["neck_rises_deg"])
        self.neck_hat = np.array([np.cos(n), 0, np.sin(n)])

    flask_top = U.Uncap.flask_top
    held_L = U.Uncap.held

    def first_L(self):
        return {"arm": "L", "to": [-0.15, LINE_Y, 1.06], "speed": 0.05}       # arm L looks straight down on the flask (its 30-degree start posture)

    def sh(self, s_mm, h_mm, shift=(0, 0, 0)):
        """A point of the tilted flask (s, h in mm, in its middle plane) in the robot frame."""
        return L_TILT + (s_mm - GRIP_SH[0]) * MM * self.s_hat + (h_mm - GRIP_SH[1]) * MM * self.h_hat + np.asarray(shift, float)

    # ------------------------------------------------------------------ measurements
    def pipette_seen(self, k, tip, a_up, s0_mm, s1_mm):
        """Does arm L's depth show the pipette's body where it must be? Readings are taken on the side of the body that
        faces the camera, between s0 and s1 mm up from the tip (the tapered tip is thinner: its stated sizes). Returns
        (readings, median error of the distance from the axis in m, median sideways (y) offset in m) or None."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        err, side = [], []
        for s in np.arange(s0_mm, s1_mm, 3.0):
            C = tip + a_up * s * MM
            rad = self.tip_r + (self.pip_r - self.tip_r) * min(s, self.tip_len) / self.tip_len
            v = cam.p - C
            v = v - a_up * (v @ a_up)
            S = C + rad * v / np.linalg.norm(v)
            px, zc = cam.project(S)
            if zc < 0.07 or not (4 <= px[0] < cam.w - 4 and 4 <= px[1] < cam.h - 4):
                continue
            P = geom.point_at(cam, d, px[0], px[1], r=1)
            if P is None:
                continue
            w = P - tip
            err.append(float(np.linalg.norm(w - a_up * (w @ a_up))) - rad)
            side.append(float(P[1] - C[1]))
        if len(err) < 6:
            return None
        return len(err), float(np.median(np.abs(err))), float(np.median(side))

    def pipette_fit(self, k, tip, a_up, s0, s1):
        """Where the pipette's body really is, between s0 and s1 (m) up from where its tip is expected: a circle of the
        body's radius fitted to arm L's depth readings, seen along the pipette. Returns (offset of the real axis from the
        expected one, rms, readings) or None."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        px, zc = cam.project(tip + a_up * (s0 + s1) / 2)
        if zc < 0.07:
            return None
        X, _ = geom.cloud_near(cam, d, px[0], px[1], 330)
        e1 = np.array([0, 1.0, 0])
        e2 = np.cross(a_up, e1)
        rel = X - tip
        along = rel @ a_up
        q = np.stack([rel @ e1, rel @ e2], axis=1)
        m = (along > s0) & (along < s1) & (np.linalg.norm(q, axis=1) < 0.008 + self.pip_r)
        if m.sum() < 200:
            return None
        v = cam.p - tip
        vq = np.array([v @ e1, v @ e2])
        cq = np.median(q[m], axis=0) - vq / np.linalg.norm(vq) * self.pip_r * 0.6
        for _ in range(3):
            sel = m & (np.abs(np.linalg.norm(q - cq, axis=1) - self.pip_r) < 2.5 * MM)
            if sel.sum() < 150:
                return None
            cq, rms = circle_fixed(q[sel], self.pip_r, cq)
        return e1 * cq[0] + e2 * cq[1], rms, int(sel.sum())

    def tip(self, pitch_deg):
        """tip_off, corrected by where this episode's pipette was measured to be in arm R's grip."""
        off, a_up = tip_off(pitch_deg)
        return off + np.array(self.S.get("pipette", {}).get("shift", [0.0, 0.0, 0.0])), a_up

    def mouth_disc(self, k, expect):
        """The neck's mouth (seen by depth as a flat disc) near where it must be: (centre, width across y, height in its
        own plane, readings) or None."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        px, zc = cam.project(expect)
        if zc < 0.07 or not (40 <= px[0] < cam.w - 40 and 40 <= px[1] < cam.h - 40):
            return None
        X, _ = geom.cloud_near(cam, d, px[0], px[1], 150)
        if len(X) < 200:
            return None
        rel = X - expect
        along = rel @ self.neck_hat
        near = np.linalg.norm(rel - np.outer(along, self.neck_hat), axis=1) < 15 * MM
        m = near & (np.abs(along) < 5 * MM)
        if m.sum() < 150:
            return None
        a0 = float(np.median(along[m]))                                    # the disc's plane
        m = near & (np.abs(along - a0) < 1.2 * MM)
        if m.sum() < 150:
            return None
        e2 = np.cross(self.neck_hat, np.array([0, 1.0, 0]))
        y, e = rel[m][:, 1], rel[m] @ e2
        y0, y1, e0, e1 = (float(np.percentile(q, p)) for q, p in ((y, 1), (y, 99), (e, 1), (e, 99)))
        C = expect + self.neck_hat * a0 + np.array([0, 1.0, 0]) * (y0 + y1) / 2 + e2 * (e0 + e1) / 2
        return C, y1 - y0, e1 - e0, int(m.sum())

    # ------------------------------------------------------------------ phases
    def flask(self):
        ph = "3 measure the lying flask (arm L's camera, straight down)"
        k = self.S["survey_prog"]["k"]
        names = ["flask_body"]
        pts, who = self.points(ph, k, "L", names)
        if pts["flask_body"] is None:
            self.ask_teacher(ph, k, "L", names, "no flask_body point")
        F, why = self.flask_top(k, "L", pts["flask_body"])
        if F is None:
            self.ask_teacher(ph, k, "L", names, "flask: " + why)
        a, base = F["a"], F["base"]
        turn = float(np.degrees(np.arctan2(a[1], a[0])))
        if abs(turn) > 12.0:
            self.ask_teacher(ph, k, "L", names, f"the flask's axis is turned {turn:.1f} degrees from the line between the arms")
        c = base + a * GRIP_SH[0] * MM
        if abs(c[0] - L_HOLD_X) > 0.03 or abs(c[1] - LINE_Y) > 0.025:
            self.ask_teacher(ph, k, "L", names, f"the flask's body would be at {c.round(4).tolist()}, not near the middle of the bench")
        self.S["flask"] = {"k": k, "turn_deg": turn, "grip_xy": c.tolist(), "patch_mm": [F["L"] / MM, F["W"] / MM], "who": who}
        self.log(ph, "flask measured", turn_deg=round(turn, 2), grip_xy=[round(v, 4) for v in c], patch_mm=[round(F["L"] / MM, 1), round(F["W"] / MM, 1)], who=who)

    def pipette_check(self):
        ph = "4 is the pipette where arm R's joints put it? (arm L's camera)"
        prog = self.S.setdefault("check_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "L", "to": [-0.22, LINE_Y, 1.111], "speed": 0.05},
                                    {"arm": "R", "to": [0.2, LINE_Y, 1.35], "rot": rl(T.rot_R(-90.0, 2.0)), "joints": True},
                                    {"arm": "R", "to": pl(R_CHECK), "speed": 0.03}, {"wait": 1.0},
                                    {"arm": "L", "to": [-0.22, LINE_Y, 1.15], "speed": 0.03}, {"arm": "L", "to": pl(L_CHECK), "speed": 0.02}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "bringing the pipette over the bench was stopped: " + bad.get("error", ""))
            self.held(r, ph, "with the pipette over the bench")
            prog["k"] = k
            self.save()
        k = prog["k"]
        tool = np.array(self.arm(self.reply(k), "R")["tool_point"])
        off, a_up = tip_off(2.0)
        fit = self.pipette_fit(k, tool + off, a_up, 0.06, 0.19)             # the grip on the handle is never quite the driver's: measure, do not assume
        if fit is None or fit[1] > 0.5 * MM or np.linalg.norm(fit[0]) > 4 * MM:
            raise NeedTeacher("takeover", ph, f"arm L's depth does not show the pipette near where the grip should put it ({None if fit is None else (np.round(fit[0] / MM, 2).tolist(), round(fit[1] / MM, 2))})")
        self.S["pipette"] = {"k": k, "shift": fit[0].tolist(), "rms_mm": fit[1] / MM, "readings": fit[2]}
        self.save()
        seen = self.pipette_seen(k, tool + off + fit[0], a_up, 50.0, 190.0)
        if seen is None or seen[1] > 0.6 * MM:
            raise NeedTeacher("takeover", ph, f"the corrected line does not lie on the pipette ({seen})")
        self.log(ph, "pipette measured in arm R's grip", shift_mm=[round(v / MM, 2) for v in fit[0]], rms_mm=round(fit[1] / MM, 2), left_off_axis_mm=round(seen[1] / MM, 2))

    def take_flask(self):
        ph = "5 take the flask straight down and square it to the line"
        F = self.S["flask"]
        c, turn = F["grip_xy"], F["turn_deg"]
        prog = self.S.setdefault("takef_prog", {})
        if "k" not in prog:
            Rg = rl(tilted_rot("L", 0.0, turn))
            k, r, bad = self.moves([{"arm": "R", "to": pl(R_PARK), "speed": 0.03},
                                    {"arm": "L", "to": [c[0], c[1], L_CARRY_Z], "rot": Rg, "speed": 0.03}, {"arm": "L", "grip_mm": 64},
                                    {"arm": "L", "to": [c[0], c[1], self.bench + 0.045], "speed": 0.01}, {"arm": "L", "to": [c[0], c[1], self.bench + 0.010], "speed": 0.008},
                                    {"arm": "L", "grip_mm": 49}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "taking the flask was stopped: " + bad.get("error", ""))
            self.held_L(r, "L", U.FLASK_GRIP, ph, "after closing on the flask")
            prog["k"] = k
            self.save()
        if "up" not in prog:
            k, r, bad = self.moves([{"arm": "L", "d": [0, 0, 0.02], "frame": "world", "speed": 0.005}, {"arm": "L", "to": [c[0], c[1], L_CARRY_Z], "speed": 0.01},
                                    {"arm": "L", "to": [L_HOLD_X, LINE_Y, L_CARRY_Z], "rot": rl(tilted_rot("L", 0.0)), "speed": 0.008}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "lifting and squaring the flask was stopped: " + bad.get("error", ""))
            self.held_L(r, "L", U.FLASK_GRIP, ph, "after lifting the flask")
            prog["up"] = k
            self.save()
        self.log(ph, "flask held level on the line between the arms", turned_back_deg=round(turn, 2))

    def tilt(self):
        ph = "6 tilt the flask neck-up and measure its mouth"
        prog = self.S.setdefault("tilt_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "L", "to": pl(L_TILT), "rot": rl(tilted_rot("L", TILT)), "speed": 0.008}, {"wait": 2.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the tilting move was stopped: " + bad.get("error", ""))
            self.held_L(r, "L", U.FLASK_GRIP, ph, "after tilting")
            prog["k"] = k
            self.save()
        k = prog["k"]
        tool = np.array(self.arm(self.reply(k), "L")["tool_point"])
        E = self.sh(*MOUTH_SH) + (tool - L_TILT)
        Md = self.mouth_disc(k, E)
        if Md is None:
            raise NeedTeacher("takeover", ph, "arm L's depth shows no flat mouth where the tilted flask's mouth must be")
        C, wy, we, n = Md
        shift = C - self.sh(*MOUTH_SH)
        if abs(wy - self.neck_od) > 3.5 * MM or abs(we - self.neck_od) > 3.5 * MM or abs(shift[1]) > 4 * MM or np.linalg.norm(shift[[0, 2]]) > 3.5 * MM:
            raise NeedTeacher("takeover", ph, f"the mouth measures {wy / MM:.1f} mm across and stands {np.round(shift / MM, 1).tolist()} mm from where the grip puts it")
        self.S["mouth"] = {"k": k, "centre": C.tolist(), "shift": shift.tolist(), "across_mm": wy / MM, "readings": n}
        self.log(ph, "flask tilted; mouth measured", shift_mm=[round(v / MM, 2) for v in shift], across_mm=round(wy / MM, 1), readings=n)

    def line(self):
        """The pipette's line in the tilted flask: the aim for the tip's end, the axis from there up and out, and arm R's tool point with the tip at the aim."""
        shift = self.S["mouth"]["shift"]
        aim = self.sh(*AIM_SH, shift)
        off, a_up = self.tip(PITCH)
        return aim, a_up, aim - off

    def insert(self):
        ph = "7 pipette in along its own axis, through the middle of the neck"
        aim, a_up, tool_in = self.line()
        mouth = np.array(self.S["mouth"]["centre"])
        to_mouth = float((mouth - aim) @ a_up)                             # along the pipette from the aim to the mouth's plane
        prog = self.S.setdefault("insert_prog", {"stops": []})
        stops = (to_mouth + 0.030, to_mouth - 0.008, 0.027, 0.0)           # the tip's end this far up the line from the aim
        speeds = (0.02, 0.005, 0.004, 0.003)
        while len(prog["stops"]) < len(stops):
            i = len(prog["stops"])
            tool = tool_in + a_up * stops[i]
            mv = {"arm": "R", "to": pl(tool), "rot": rl(T.rot_R(-90.0, PITCH)), "speed": speeds[i]}
            k, r, bad = self.moves([mv, {"wait": 1.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, f"stop {i} of the way in was stopped: " + bad.get("error", ""))
            self.held(r, ph, f"at stop {i} of the way in")
            now = np.array(self.arm(r, "R")["tool_point"])
            off, _ = self.tip(PITCH)
            up_to = to_mouth - stops[i]                                    # how far up from the tip the mouth is now (negative: the tip is outside)
            s0 = max(2.0, up_to / MM + 4.0)                                # the part just outside the mouth: all of the pipette that arm L's camera has in view
            seen = self.pipette_seen(k, now + off, a_up, s0, s0 + 60.0)
            if i == 0 and seen is None:
                seen = (0, 0.0, 0.0)                                       # 30 mm outside the mouth the tip is not yet in arm L's picture
            if seen is None or seen[1] > 0.8 * MM or abs(seen[2]) > 1.5 * MM:
                raise NeedTeacher("takeover", ph, f"at stop {i} arm L's depth does not show the pipette on its line outside the mouth ({seen})")
            lateral = float((now + off)[1] - (mouth[1]))
            if abs(lateral) > 1.2 * MM:
                raise NeedTeacher("takeover", ph, f"at stop {i} the pipette is {lateral / MM:.1f} mm to the side of the mouth's middle")
            prog["stops"].append({"k": k, "tip_up_mm": stops[i] / MM, "off_axis_mm": seen[1] / MM, "side_mm": seen[2] / MM})
            self.save()
        self.S["insert"] = {"k": prog["stops"][-1]["k"]}
        self.log(ph, "tip at the bottom corner by the base", stops=[round(s["off_axis_mm"], 2) for s in prog["stops"]])

    def read(self, k):
        aim, a_up, tool_in = self.line()
        tool = np.array(self.arm(self.reply(k), "R")["tool_point"])
        off, _ = self.tip(PITCH)
        cam = self.cam(k, "L")
        img = cv2.imread(str(self.img(k, "L"))).astype(np.float32)
        tip, top, seen = tool + off, 0.0, 0
        for s in np.arange(4.0, 240.0, 2.0):
            px, zc = cam.project(tip + a_up * s * MM)
            ui, vi = int(round(px[0])), int(round(px[1]))
            if zc <= 0 or not (3 <= ui < cam.w - 3 and 3 <= vi < cam.h - 3):
                continue
            seen += 1
            b, g, r_ = np.median(img[vi - 2:vi + 3, ui - 2:ui + 3].reshape(-1, 3), axis=0)
            if r_ - g > 22 and r_ - b > 8:
                top = s
        return (T.ml_at(top) if top > 0 else 0.0), top, seen

    def draw(self):
        ph = "8 draw up the medium"
        prog = self.S.setdefault("draw_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"pump_ml": 9.0}, {"wait": 2.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the pump command failed: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        ml, top, seen = self.read(prog["k"])
        prog["read_ml"], prog["column_mm"] = ml, top
        self.save()
        if ml < 3.9:
            raise NeedTeacher("takeover", ph, f"after pumping, the pink column outside the mouth reads only {ml:.1f} ml ({top:.0f} mm); the tip is still in the flask at the aim")
        self.log(ph, "pumped; the column read while the tip is still in the flask", read_ml=round(ml, 2), column_mm=top)

    def withdraw(self):
        ph = "9 pipette out along its axis; read it; flask back on the bench"
        aim, a_up, tool_in = self.line()
        prog = self.S.setdefault("out_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "R", "d": pl(a_up * 0.125), "frame": "world", "speed": 0.004}, {"wait": 1.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "taking the pipette out was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after taking the pipette out")
            prog["k"] = k
            self.save()
        if "down" not in prog:
            k, r, bad = self.moves([{"arm": "R", "d": [0.10, 0, 0], "frame": "world", "speed": 0.02},
                                    {"arm": "L", "to": [L_HOLD_X, LINE_Y, L_CARRY_Z], "rot": rl(tilted_rot("L", 0.0)), "speed": 0.008}, {"wait": 1.0},
                                    {"arm": "L", "to": [L_HOLD_X, LINE_Y, self.bench + 0.0108], "speed": 0.005}, {"arm": "L", "grip_mm": 64}, {"wait": 0.5},
                                    {"arm": "L", "to": [L_HOLD_X, LINE_Y, L_CARRY_Z], "speed": 0.01}, {"arm": "L", "to": [-0.22, LINE_Y, L_CARRY_Z], "speed": 0.03}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "laying the flask down was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after laying the flask down")
            prog["down"] = k
            self.save()
        if "view" not in prog:                                              # the view in which arm L's camera shows the pipette from the tip to ring 7
            k, r, bad = self.moves([{"arm": "L", "to": [-0.22, LINE_Y, 1.15], "rot": rl(tilted_rot("L", 30.0)), "speed": 0.03},
                                    {"arm": "R", "to": pl(R_CHECK), "speed": 0.02}, {"arm": "L", "to": pl(L_CHECK), "speed": 0.02}, {"wait": 1.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the moves to the reading view were stopped: " + bad.get("error", ""))
            self.held(r, ph, "at the end")
            prog["view"] = k
            self.save()
        ml, top, seen = self.read(prog["view"])
        prog["read_ml"], prog["column_mm"] = ml, top
        self.save()
        if seen < 40:
            raise NeedTeacher("takeover", ph, "arm L's camera does not see the pipette to read it")
        if ml < 4.0:
            raise NeedTeacher("takeover", ph, f"the pink column in the pipette reads {ml:.1f} ml ({top:.0f} mm), less than the 4 ml wanted; the pipette is out and the flask is back on the bench")
        self.S["verdict"] = "done"
        self.S["result"] = {"read_ml": ml, "column_mm": top}
        self.log(ph, "medium in the pipette, flask back on the bench: believed done", read_ml=round(ml, 2))


if __name__ == "__main__":
    B.main(Tilt)
