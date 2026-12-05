"""The pipetting recipe for the two-arm robot: data/twoarm/pipette_transfer/skills.md (what Fable's drivers arrived at
with the two wrist cameras) written as a program. The small model says where the controller's handle and the two
bottles' mouths are in a picture; the rest is measurement by depth, the stated sizes, moves and checks. See
recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_transfer.py <episode dir>

Arm R takes the pipette controller out of its stand by the handle, puts the pipette's tip into the media bottle along
the pipette's own axis, draws up 5 ml, carries it to the empty bottle and lets it out there. Arm L only looks: its
camera measures the bottles' mouths and reads how far the pink column stands in the pipette (arm R's own camera
cannot see the pipette past the controller's head).
From the drivers' notes, not from task.json: where the controller's stand is (it does not move), how the handle is
gripped and pulled out, where the pipette's tip is from the tool point for that grip (0.333 m, 46.6 degrees below the
tool's axis, 1.7 mm left; 2.5 mm higher when pitched 20 degrees), the 20-degree pitch at the bottles, the view poses.
"""
from __future__ import annotations

import cv2
import numpy as np

import recipe5_base as B
from recipe5_base import MM, NeedTeacher, geom, pl, rl

AX_R, AX_L = np.array([0.45, 0.42]), np.array([-0.45, 0.42])
STAND_AZ, PRE_OUT, PRE_Z = 30.0, 0.30, 1.195       # the stand: 30 degrees from +y toward +x from arm R's axis; pre-grasp 0.30 m out
TIP = (0.333, 46.6, 0.0017)                        # tool point -> tip: distance, degrees below the tool's axis, to the left
PITCH = 20.0                                       # degrees below level at the bottles (the pipette then leans 9.7 degrees)
HANDLE_GRIP = (29.3, 30.9, 45.0)
RAKE = 0.082                                       # the handle's back face: metres further out per metre of height (0.339 m out at z 1.137, 0.345 at z 1.21)
L_VIEWS = ((-0.1689, 0.7714, 1.25), (-0.0657, 0.6541, 1.25))


def u_of(az_deg):
    a = np.radians(az_deg)
    return np.array([np.sin(a), np.cos(a), 0.0])


def rot_R(az_deg, pitch_deg=0.0):
    """Arm R's gripper pointing along azimuth az (from +y toward +x), pitched down from level, camera on top."""
    u, t = u_of(az_deg), np.radians(pitch_deg)
    up = np.array([0, 0, 1.0])
    z = u * np.cos(t) - up * np.sin(t)
    x = -up * np.cos(t) - u * np.sin(t)
    return np.stack([x, np.cross(z, x), z], axis=1)


def tip_from_tool(az_deg, pitch_deg):
    """The pipette tip's place from the tool point, and the pipette's axis from the tip upward."""
    u, up = u_of(az_deg), np.array([0, 0, 1.0])
    a = np.radians(TIP[1] + pitch_deg)
    left = np.cross(up, u)
    off = TIP[0] * (np.cos(a) * u - np.sin(a) * up) + TIP[2] * left + up * (0.0025 if pitch_deg >= 15 else 0.0)
    lean = np.radians(29.7 - pitch_deg)
    return off, -u * np.sin(lean) + up * np.cos(lean)


def level_L(p):
    """Arm L level at p, pointing away from its own axis, camera on top: the move."""
    h = np.array([p[0] - AX_L[0], p[1] - AX_L[1], 0.0])
    z = h / np.linalg.norm(h)
    x = np.array([0, 0, -1.0])
    return {"arm": "L", "to": pl(p), "rot": rl(np.stack([x, np.cross(z, x), z], axis=1)), "joints": True}


def ml_at(s_mm):
    """Millilitres in the pipette when the liquid stands s mm up from the tip's end (from the stated sizes)."""
    cone = 0.815
    return cone * (s_mm / 42.0) ** 3 if s_mm < 42.0 else cone + (s_mm - 42.0) * 0.05027


class Transfer(B.Run):
    PHASES = ["survey", "take_controller", "bottles", "draw", "carry", "let_out"]

    def __init__(self, D):
        super().__init__(D)
        b = self.dims["bottle"]
        self.rim_z = self.bench + b["height"] * MM
        self.neck_or = b["neck_outer_diameter"] * MM / 2
        self.handle_w = self.dims["controller"]["handle_width_thin_side"] * MM

    def held(self, r, ph, what):
        w, p = self.grip(r, "R")
        if not (HANDLE_GRIP[0] <= w <= HANDLE_GRIP[1]) or p < HANDLE_GRIP[2]:
            raise NeedTeacher("takeover", ph, f"{what}: arm R's jaws are at {w} mm with {p} N: the controller is not held as it should be")

    # ------------------------------------------------------------------ measurements
    def mouth(self, k, uv):
        """A bottle's mouth from arm L's depth: the rim's top is a level ring at the stated height. Returns (centre xyz, width) or None."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        r = geom.level_patch(cam, d, uv, self.rim_z - 3.5 * MM, self.rim_z + 3.5 * MM, half_px=80)
        if r is None or len(r[0]) < 60:
            return None
        X = r[0]
        lo, hi = np.percentile(X[:, :2], 2, axis=0), np.percentile(X[:, :2], 98, axis=0)
        return np.array([(lo[0] + hi[0]) / 2, (lo[1] + hi[1]) / 2, self.rim_z]), float(np.max(hi - lo))

    def handle_face(self, k, uv):
        """The handle's back face from arm R's depth at the pre-grasp: (point on the face's middle, width across) or None."""
        cam, d = self.cam(k, "R"), self.depth(k, "R")
        P = geom.point_at(cam, d, *uv, r=4)
        if P is None:
            return None
        u = u_of(STAND_AZ)
        e = np.array([u[1], -u[0], 0.0])
        X, _ = geom.cloud_near(cam, d, uv[0], uv[1], 220)
        rel = X - P
        m = (np.abs(rel @ u) < 6 * MM) & (np.abs(rel[:, 2]) < 14 * MM) & (np.abs(rel @ e) < 30 * MM)
        if m.sum() < 200:
            return None
        t = rel[m] @ e
        t0, t1 = np.percentile(t, 1), np.percentile(t, 99)
        return P + e * (t0 + t1) / 2 + u * float(np.median(rel[m] @ u)), float(t1 - t0)

    def pink_ml(self, k, tool, az, pitch):
        """How much is in the pipette, read from arm L's colour picture: how far up from the tip the column is pink."""
        cam = self.cam(k, "L")
        img = cv2.imread(str(self.img(k, "L"))).astype(np.float32)
        off, a_up = tip_from_tool(az, pitch)
        tip = np.asarray(tool) + off
        top = 0.0
        seen = 0
        for s in np.arange(4.0, 240.0, 2.0):
            px, zc = cam.project(tip + a_up * s * MM)
            ui, vi = int(round(px[0])), int(round(px[1]))
            if zc <= 0 or not (3 <= ui < cam.w - 3 and 3 <= vi < cam.h - 3):
                continue
            seen += 1
            b, g, r_ = np.median(img[vi - 2:vi + 3, ui - 2:ui + 3].reshape(-1, 3), axis=0)
            if r_ - g > 22 and r_ - b > 8:
                top = s
        return (ml_at(top) if top > 0 else 0.0), top, seen

    # ------------------------------------------------------------------ phases
    def first_L(self):
        return level_L(L_VIEWS[0])                                         # where arm L goes while arm R goes to the stand

    def survey(self):
        ph = "1 arm R to the stand, arm L to its first view"
        prog = self.S.setdefault("survey_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "R", "grip_mm": 50}, {"arm": "R", "to": [0.15, 0.42, 1.30], "rot": rl(rot_R(-90.0)), "joints": True}, self.first_L()])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the first moves were stopped: " + bad.get("error", ""))
            q = list(self.arm(r, "R")["joints"])
            q[0] = q[0] + np.radians(STAND_AZ + 90.0)                       # arm R's joint 1 grows with the azimuth
            k, r, bad = self.moves([{"arm": "R", "q": [round(v, 4) for v in q]}, {"arm": "R", "d": [0, 0, PRE_Z - 1.30], "frame": "world", "speed": 0.03}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "arm R could not get to the stand: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        self.log(ph, "arm R at the pre-grasp before the stand")

    def take_controller(self):
        ph = "2 take the controller"
        k = self.S["survey_prog"]["k"]
        prog = self.S.setdefault("take_prog", {})
        u = u_of(STAND_AZ)
        if "k" not in prog:
            pts, who = self.points(ph, k, "R", ["controller_handle"])
            Hf = None if pts["controller_handle"] is None else self.handle_face(k, pts["controller_handle"])
            if Hf is None or abs(Hf[1] - self.handle_w) > 4 * MM:
                self.ask_teacher(ph, k, "R", ["controller_handle"], f"no handle-wide upright face at the controller_handle point ({None if Hf is None else round(Hf[1] / MM, 1)} mm)")
            face, w = Hf
            tool = np.array(self.arm(self.reply(k), "R")["tool_point"])
            ahead = float((face - tool) @ u)
            if not (0.02 < ahead < 0.09):
                self.ask_teacher(ph, k, "R", ["controller_handle"], f"the handle's face is {ahead / MM:.0f} mm ahead of the gripper, not 30-60")
            goal = np.array([face[0], face[1], PRE_Z]) + u * (0.018 + RAKE * (PRE_Z - face[2]))     # the back face leans: where the jaws close it is further out than where it was measured
            kk, r, bad = self.moves([{"arm": "R", "to": pl(goal), "rot": rl(rot_R(STAND_AZ)), "speed": 0.008}, {"arm": "R", "grip_mm": 27}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "going onto the handle was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after closing on the handle")
            prog.update({"k": kk, "face": face.tolist(), "width_mm": w / MM, "who": who})
            self.save()
        if "out" not in prog:
            kk, r, bad = self.moves([{"arm": "R", "d": pl(-u * 0.04), "frame": "world", "speed": 0.005}, {"arm": "R", "d": [0, 0, 0.09], "frame": "world", "speed": 0.02},
                                     {"arm": "R", "to": pl(np.array([*(AX_R + u[:2] * 0.25), 1.38])), "speed": 0.03}, {"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "taking the controller out of its stand was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after taking the controller out")
            prog["out"] = kk
            self.save()
        self.S["take"] = {"k": prog["out"], "handle_width_mm": prog["width_mm"], "who": prog["who"]}
        self.log(ph, "controller out of its stand, in arm R's jaws", handle_width_mm=round(prog["width_mm"], 1), who=prog["who"])

    def bottles(self):
        ph = "3 measure the bottles' mouths (arm L's camera)"
        prog = self.S.setdefault("bottle_prog", {"views": []})
        names = ["media_bottle_mouth", "empty_bottle_mouth"]
        while len(prog["views"]) < len(L_VIEWS):
            i = len(prog["views"])
            if i == 0:
                k = self.S["take"]["k"]                                    # arm L has stood at its first view since the start
            else:
                k, r, bad = self.moves([level_L(L_VIEWS[i]), {"wait": 0.3}])
                if bad is not None:
                    raise NeedTeacher("takeover", ph, "arm L's view move was stopped: " + bad.get("error", ""))
            pts, who = self.points(ph, k, "L", names)
            got = {}
            for n in names:
                M = None if pts[n] is None else self.mouth(k, pts[n])
                if M is None or not (2 * self.neck_or - 6 * MM < M[1] < 2 * self.neck_or + 8 * MM):
                    self.ask_teacher(ph, k, "L", names, f"no bottle rim at the {n} point")
                got[n] = M[0].tolist()
            if np.linalg.norm(np.array(got[names[0]]) - np.array(got[names[1]])) < 0.08:
                self.ask_teacher(ph, k, "L", names, "the two points are on the same bottle")
            prog["views"].append({"k": k, "mouths": got, "who": who})
            self.save()
        out = {}
        for n in names:
            P = np.array([v["mouths"][n] for v in prog["views"]])
            if np.linalg.norm(P[0] - P[1]) > 4 * MM:
                raise NeedTeacher("takeover", ph, f"the two views put the {n} {np.linalg.norm(P[0] - P[1]) / MM:.1f} mm apart")
            out[n] = P.mean(axis=0).tolist()
        self.S["mouths"] = out
        self.log(ph, "mouths measured", **{n: [round(v, 4) for v in p] for n, p in out.items()})

    def hover(self, M, inside_mm):
        """Tool pose that holds the tip 30 mm above a mouth, on the line that crosses the rim's plane inside_mm on arm R's side of its middle."""
        M = np.asarray(M)
        az = float(np.degrees(np.arctan2(M[0] - AX_R[0], M[1] - AX_R[1])))
        for _ in range(3):                                                 # the 1.7 mm to the left turns the azimuth a little
            off, a_up = tip_from_tool(az, PITCH)
            cross = M - u_of(az) * inside_mm * MM
            tip = cross + a_up * (0.030 / a_up[2])
            tool = tip - off
            az = float(np.degrees(np.arctan2(tool[0] - AX_R[0], tool[1] - AX_R[1])))
        return az, tool, a_up

    def draw(self):
        ph = "4 draw up 5 ml from the media bottle"
        prog = self.S.setdefault("draw_prog", {})
        az, tool, a_up = self.hover(self.S["mouths"]["media_bottle_mouth"], 4.5)
        if "k" not in prog:
            r0 = self.reply(self.next_k() - 1)
            q = list(self.arm(r0, "R")["joints"])
            q[0] = q[0] + np.radians(az - STAND_AZ)
            down = (self.rim_z + 0.030 - (self.bench + 0.015)) / a_up[2]     # along the pipette, to 15 mm above the bench
            k, r, bad = self.moves([{"arm": "R", "q": [round(v, 4) for v in q]}, {"arm": "R", "to": pl(tool), "rot": rl(rot_R(az, PITCH)), "speed": 0.03},
                                    {"arm": "R", "d": pl(-a_up * down), "frame": "world", "speed": 0.005}, {"pump_ml": 5.0}, {"wait": 2.0},
                                    {"arm": "R", "d": pl(a_up * down), "frame": "world", "speed": 0.005}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "drawing up was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after drawing up")
            prog["k"] = k
            self.save()
        k = prog["k"]
        ml, top, seen = self.pink_ml(k, self.arm(self.reply(k), "R")["tool_point"], az, PITCH)
        prog["read_ml"], prog["column_mm"] = ml, top
        self.save()
        if seen < 40:
            raise NeedTeacher("takeover", ph, "arm L's camera does not see the pipette to read it")
        if not (4.3 <= ml <= 5.7):
            raise NeedTeacher("takeover", ph, f"the pink column in the pipette reads {ml:.1f} ml ({top:.0f} mm), not 5")
        self.S["draw"] = {"k": k, "read_ml": ml, "az": az}
        self.log(ph, "5 ml drawn up", read_ml=round(ml, 2), column_mm=top)

    def carry(self):
        ph = "5 to the empty bottle"
        az, tool, a_up = self.hover(self.S["mouths"]["empty_bottle_mouth"], 2.0)
        k, r, bad = self.moves([{"arm": "R", "to": pl(tool), "rot": rl(rot_R(az, PITCH)), "speed": 0.02}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "the move to the empty bottle was stopped: " + bad.get("error", ""))
        self.held(r, ph, "over the empty bottle")
        ml, top, seen = self.pink_ml(k, self.arm(r, "R")["tool_point"], az, PITCH)
        if seen >= 40 and ml < 4.0:
            raise NeedTeacher("takeover", ph, f"the pipette reads only {ml:.1f} ml after the carry")
        self.S["carry"] = {"k": k, "az": az, "read_ml": ml}
        self.log(ph, "tip over the empty bottle", read_ml=round(ml, 2))

    def let_out(self):
        ph = "6 let out into the empty bottle"
        az, tool, a_up = self.hover(self.S["mouths"]["empty_bottle_mouth"], 2.0)
        prog = self.S.setdefault("out_prog", {})
        if "k" not in prog:
            down = 0.055 / a_up[2]                                          # from 30 mm above the rim to 25 mm below it
            k, r, bad = self.moves([{"arm": "R", "d": pl(-a_up * down), "frame": "world", "speed": 0.005}, {"pump_ml": 0.0}, {"wait": 2.5},
                                    {"arm": "R", "d": pl(a_up * down), "frame": "world", "speed": 0.005}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "letting out was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after letting out")
            prog["k"] = k
            self.save()
        k = prog["k"]
        ml, top, seen = self.pink_ml(k, self.arm(self.reply(k), "R")["tool_point"], az, PITCH)
        if seen >= 40 and ml > 0.6:
            raise NeedTeacher("takeover", ph, f"the pipette still reads {ml:.1f} ml after letting out")
        self.S["verdict"] = "done"
        self.S["let_out"] = {"k": k, "read_ml": ml}
        self.log(ph, "let out; pipette reads empty: believed done", read_ml=round(ml, 2))


if __name__ == "__main__":
    B.main(Transfer)
