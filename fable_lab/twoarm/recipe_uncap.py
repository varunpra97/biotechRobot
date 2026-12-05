"""The flask-uncapping recipe for the two-arm robot: data/twoarm/uncap_flask/skills.md (what Fable's drivers arrived
at with the two wrist cameras, PROVEN twice) written as a program. The small model says where the flask's body and
its cap are in a picture; the rest is measurement by depth, the stated sizes, moves and checks. See recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_uncap.py <episode dir>

Arm L takes the lying flask across its width and lifts it 250 mm, level; arm R comes onto the cap along the neck's own
axis (15 degrees below level), unscrews in two grips (7 rad in all), tests that the cap is free and takes it clear.
From the drivers' notes, not from task.json: the look-down poses, the lift height, the jaw widths and what they stop
at, the turn in pieces of 1.5 rad with one re-grip, and that the thread gives no travel along its axis.
"""
from __future__ import annotations

import numpy as np

import recipe5_base as B
from recipe5_base import MM, NeedTeacher, geom, pl, rl, tilted_rot

LIFT = 0.250
CAP_GRIP = (22.3, 24.8, 30.0)            # the jaws stop at 23.6 mm on the cap with 49-56 N: lowest, highest width, least push
FLASK_GRIP = (49.0, 51.0, 40.0)          # 50 mm on the flask's width with 60 N


class Uncap(B.Run):
    PHASES = ["look", "take", "lift", "onto_cap", "unscrew", "pull"]

    def __init__(self, D):
        super().__init__(D)
        f, c = self.dims["flask"], self.dims["flask_cap"]
        self.body_len, self.width, self.height, self.shoulder = f["body_length"] * MM, f["width"] * MM, f["height_lying"] * MM, f["shoulder_length"] * MM
        self.neck_up = np.radians(f["neck_rises_deg"])
        # along the flask from its bottom end: where the cap's end face is, and how high its middle is when the flask lies
        neck_base = self.body_len + self.shoulder - 2 * MM
        along = f["neck_length"] * MM + (c["length"] - c["covers_neck"]) * MM
        self.cap_end_s = neck_base + along * np.cos(self.neck_up)
        self.cap_end_h = f["neck_axis_height_at_shoulder_lying"] * MM + along * np.sin(self.neck_up)

    def held(self, r, arm, lim, ph, what):
        w, p = self.grip(r, arm)
        if not (lim[0] <= w <= lim[1]) or p < lim[2]:
            raise NeedTeacher("takeover", ph, f"{what}: arm {arm}'s jaws are at {w} mm with {p} N, not {lim[0]}-{lim[1]} mm with {lim[2]} N or more")

    # ------------------------------------------------------------------ measurements
    def flask_top(self, k, c, uv):
        """The lying flask from one camera's depth: its top face is a level patch 24 mm above the bench (the patch runs on
        over the neck's top, so its length is not the body's). Returns (dict, None) or (None, why): the middle of the
        BOTTOM end's edge, and the axis pointing from there toward the neck. Which end is which: the bottom end is the
        wide one."""
        cam, d = self.cam(k, c), self.depth(k, c)
        zt = self.bench + self.height
        r = geom.level_patch(cam, d, uv, zt - 3.5 * MM, zt + 3.0 * MM, half_px=330)
        if r is None or len(r[0]) < 600:
            return None, "no level patch at the flask's height at the point"
        X = r[0][:, :2]
        m = X.mean(axis=0)
        _, _, vt = np.linalg.svd(X - m, full_matrices=False)
        a = vt[0]

        def wid(sel):
            return float(np.percentile(t[sel], 99) - np.percentile(t[sel], 1)) if sel.sum() > 30 else 0.0

        for _ in range(2):
            n = np.array([-a[1], a[0]])
            s, t = (X - m) @ a, (X - m) @ n
            s0, s1 = float(np.percentile(s, 0.7)), float(np.percentile(s, 99.3))
            if wid((s > s0 + 3 * MM) & (s < s0 + 15 * MM)) >= wid((s < s1 - 3 * MM) & (s > s1 - 15 * MM)):
                break
            a = -a                                                          # the wide end is the bottom end: the axis starts there
        body = (s > s0 + 5 * MM) & (s < s0 + self.body_len - 7 * MM)
        t0, t1 = float(np.percentile(t[body], 1)), float(np.percentile(t[body], 99))
        L, W = s1 - s0, t1 - t0
        if not (self.body_len + self.shoulder - 4 * MM < L < self.body_len + self.shoulder + 24 * MM) or abs(W - self.width) > 4 * MM:
            return None, f"the patch at the point is {L / MM:.0f} x {W / MM:.0f} mm, not a flask's top face"
        return {"base": m + a * s0 + n * (t0 + t1) / 2, "a": a, "L": L, "W": W, "n": int(len(X))}, None

    # ------------------------------------------------------------------ phases
    def look(self):
        ph = "1 look from above"
        prog = self.S.setdefault("look_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"both": {"L": {"to": [-0.15, 0.42, 1.06]}, "R": {"to": [0.08, 0.42, 1.06]}}, "speed": 0.05}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "cannot reach the look-down poses: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        names = ["flask_body", "flask_cap"]
        pts, who = self.points(ph, k, "L", names)
        if pts["flask_body"] is None:
            self.ask_teacher(ph, k, "L", names, "no flask_body point")
        T, why = self.flask_top(k, "L", pts["flask_body"])
        if T is None:
            self.ask_teacher(ph, k, "L", names, "flask: " + why)
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        Pc = None if pts["flask_cap"] is None else geom.point_at(cam, d, *pts["flask_cap"], r=3)
        if Pc is None:
            self.ask_teacher(ph, k, "L", names, "no flask_cap point with a depth reading")
        a, base = T["a"], T["base"]                                         # the axis, from the bottom end's middle toward the neck
        turn = float(np.degrees(np.arctan2(a[1], a[0])))
        cap_xy = base + a * self.cap_end_s
        if abs(turn) > 14.0:
            self.ask_teacher(ph, k, "L", names, f"the flask's axis is turned {turn:.1f} degrees from the line between the arms")
        if np.linalg.norm(Pc[:2] - (base + a * (self.cap_end_s - 7 * MM))) > 16 * MM or not (8 * MM < Pc[2] - self.bench < 36 * MM):
            self.ask_teacher(ph, k, "L", names, "the flask_cap point is not where the measured flask's cap must be")
        self.S["flask"] = {"k": k, "base": base.tolist(), "axis": a.tolist(), "turn_deg": turn, "body_centre": (base + a * self.body_len / 2).tolist(),
                           "cap_end": [float(cap_xy[0]), float(cap_xy[1]), self.bench + self.cap_end_h], "patch_mm": [T["L"] / MM, T["W"] / MM], "who": who}
        self.log(ph, "flask measured", turn_deg=round(turn, 2), patch_mm=[round(v, 1) for v in self.S["flask"]["patch_mm"]], body_centre=[round(v, 4) for v in self.S["flask"]["body_centre"]], who=who)

    def take(self):
        ph = "2 take the flask"
        Fk = self.S["flask"]
        c, R = Fk["body_centre"], rl(tilted_rot("L", 30.0, Fk["turn_deg"]))
        k, r, bad = self.moves([{"arm": "R", "to": [0.16, 0.42, 1.10], "speed": 0.05},
                                {"arm": "L", "to": [c[0], c[1], self.bench + 0.07], "rot": R, "speed": 0.03}, {"arm": "L", "grip_mm": 64},
                                {"arm": "L", "to": [c[0], c[1], self.bench + 0.010], "speed": 0.008}, {"arm": "L", "grip_mm": 49}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "taking the flask was stopped: " + bad.get("error", ""))
        self.held(r, "L", FLASK_GRIP, ph, "after closing on the flask")
        self.S["take"] = {"k": k, "grip": self.grip(r, "L")}
        self.log(ph, "flask in arm L's jaws", jaws_mm=self.S["take"]["grip"][0], push_N=self.S["take"]["grip"][1])

    def geometry(self):
        Fk = self.S["flask"]
        t = np.radians(Fk["turn_deg"])
        n = np.array([np.cos(self.neck_up) * np.cos(t), np.cos(self.neck_up) * np.sin(t), np.sin(self.neck_up)])      # the neck's axis, outward
        C = np.array(Fk["cap_end"]) + np.array([0, 0, LIFT]) + np.array(self.S.get("cap_shift", [0, 0, 0]))
        return C, n, tilted_rot("R", 75.0, Fk["turn_deg"])

    def lift(self):
        ph = "3 lift, and arm R to the neck's axis"
        C, n, R = self.geometry()
        k, r, bad = self.moves([{"arm": "L", "d": [0, 0, 0.02], "frame": "world", "speed": 0.005}, {"arm": "L", "d": [0, 0, LIFT - 0.02], "frame": "world", "speed": 0.02},
                                {"arm": "R", "to": pl(C + n * 0.10), "rot": rl(R), "joints": True}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "the lift or arm R's move to the neck's axis was stopped: " + bad.get("error", ""))
        self.held(r, "L", FLASK_GRIP, ph, "after the lift")
        self.S["lift"] = {"k": k}
        self.log(ph, "flask lifted, arm R 100 mm out on the neck's axis")

    def onto_cap(self):
        ph = "4 onto the cap"
        prog = self.S.setdefault("cap_prog", {})
        k = self.S["lift"]["k"]
        if "shift" not in prog:
            C, n, R = self.geometry()
            cam, d = self.cam(k, "R"), self.depth(k, "R")
            pts, who = self.points(ph, k, "R", ["flask_cap"])
            px = cam.project(C - n * 6 * MM)[0]
            if pts["flask_cap"] is None or np.linalg.norm(px - np.array(pts["flask_cap"])) > 60:
                self.ask_teacher(ph, k, "R", ["flask_cap"], "the flask_cap point is not on the lifted flask's cap")
            # the cap's end face by depth: the readings near the expected face, on its plane; their middle is the cap's axis
            X, _ = geom.cloud_near(cam, d, px[0], px[1], 150)
            rel = X - C
            along = rel @ n
            side = rel - np.outer(along, n)
            m = (np.abs(along) < 4 * MM) & (np.linalg.norm(side, axis=1) < 17 * MM)
            if m.sum() < 150:
                self.ask_teacher(ph, k, "R", ["flask_cap"], "no flat end face is seen by depth where the cap's end must be")
            S = side[m]
            u = np.cross(n, [0, 0, 1.0])
            u /= np.linalg.norm(u)
            v = np.cross(n, u)
            cu = (np.percentile(S @ u, 1) + np.percentile(S @ u, 99)) / 2
            cv_ = (np.percentile(S @ v, 1) + np.percentile(S @ v, 99)) / 2
            shift = u * cu + v * cv_ + n * float(np.median(along[m]))
            if np.linalg.norm(shift) > 7 * MM:
                self.ask_teacher(ph, k, "R", ["flask_cap"], f"the cap's end face is {np.linalg.norm(shift) / MM:.1f} mm from where the measured flask puts it")
            prog["shift"], prog["who"], prog["face_points"] = shift.tolist(), who, int(m.sum())
            self.S["cap_shift"] = shift.tolist()
            self.save()
        C, n, R = self.geometry()
        kk, r, bad = self.moves([{"arm": "R", "grip_mm": 36}, {"arm": "R", "to": pl(C + n * 0.03), "rot": rl(R), "speed": 0.02},
                                 {"arm": "R", "to": pl(C - n * 0.008), "speed": 0.004}, {"arm": "R", "grip_mm": 23}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "going onto the cap was stopped: " + bad.get("error", ""))
        self.held(r, "R", CAP_GRIP, ph, "after closing on the cap")
        self.held(r, "L", FLASK_GRIP, ph, "the flask, after arm R closed on the cap")
        self.S["onto_cap"] = {"k": kk, "shift_mm": [round(v / MM, 2) for v in prog["shift"]], "grip": self.grip(r, "R"), "who": prog["who"]}
        self.log(ph, "arm R's jaws on the cap", shift_mm=self.S["onto_cap"]["shift_mm"], jaws_mm=self.S["onto_cap"]["grip"][0], push_N=self.S["onto_cap"]["grip"][1])

    def unscrew(self):
        ph = "5 unscrew"
        prog = self.S.setdefault("turn_prog", {"turned": 0.0, "regripped": False})
        r = self.reply(self.next_k() - 1)
        while prog["turned"] < 6.99:
            j6 = self.arm(r, "R")["joints"][5]
            room = 3.0 - j6                                               # unscrewing raises arm R's joint 6
            if room < 0.4:
                if prog["regripped"]:
                    raise NeedTeacher("takeover", ph, f"the cap has been turned {prog['turned']:.2f} rad in two grips and is not through")
                q = list(self.arm(r, "R")["joints"])
                q[5] = -3.0
                k, r, bad = self.moves([{"arm": "R", "grip_mm": 36}, {"arm": "R", "q": [round(v, 4) for v in q]}, {"arm": "R", "grip_mm": 23}, {"wait": 0.5}])
                if bad is not None:
                    raise NeedTeacher("takeover", ph, "the re-grip was stopped: " + bad.get("error", ""))
                self.held(r, "R", CAP_GRIP, ph, "after the re-grip")
                prog["regripped"] = True
                self.save()
                continue
            step = float(min(1.5, room, 7.0 - prog["turned"]))
            k, r, bad = self.moves([{"arm": "R", "turn_tool": [0, 0, -round(step, 4)], "d": [0, 0, 0]}, {"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "a turn was stopped: " + bad.get("error", ""))
            self.held(r, "R", CAP_GRIP, ph, "while turning")
            self.held(r, "L", FLASK_GRIP, ph, "the flask, while turning")
            prog["turned"] += step
            self.save()
        self.S["unscrew"] = {"turned_rad": prog["turned"], "regripped": prog["regripped"]}
        self.log(ph, "cap turned", turned_rad=round(prog["turned"], 2), regripped=prog["regripped"])

    def pull(self):
        ph = "6 test and take the cap clear"
        prog = self.S.setdefault("pull_prog", {})
        if "k_test" not in prog:
            before = self.grip(self.reply(self.next_k() - 1), "L")
            k, r, bad = self.moves([{"arm": "R", "d": [0, 0, -0.004], "frame": "tool", "speed": 0.002}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the test pull was stopped: " + bad.get("error", ""))
            self.held(r, "R", CAP_GRIP, ph, "after the 4 mm test pull")
            self.held(r, "L", FLASK_GRIP, ph, "the flask, after the test pull")
            after = self.grip(r, "L")
            behind = float(np.abs(self.arm(r, "L")["joints_behind_their_commands_rad"]).max())
            if abs(after[0] - before[0]) > 0.3 or behind > 0.006:
                raise NeedTeacher("takeover", ph, f"the flask was pulled on by the test pull (arm L's jaws {before[0]} -> {after[0]} mm, joints behind {behind:.4f} rad): the cap is not free")
            prog["k_test"] = k
            self.save()
        k, r, bad = self.moves([{"arm": "R", "d": [0, 0, -0.012], "frame": "tool", "speed": 0.004}, {"arm": "R", "d": [0, 0, -0.064], "frame": "tool", "speed": 0.015}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "taking the cap clear was stopped: " + bad.get("error", ""))
        self.held(r, "R", CAP_GRIP, ph, "the cap, at the end")
        self.held(r, "L", FLASK_GRIP, ph, "the flask, at the end")
        self.S["verdict"] = "done"
        self.log(ph, "cap 80 mm clear, flask still held: believed done")


if __name__ == "__main__":
    B.main(Uncap)
