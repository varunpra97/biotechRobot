"""The tube-opening recipe for the two-arm robot: what Fable's fourth driver did (data/twoarm/open_tube/notes.md,
fable_04; skills.md) written as a program. The small model says where the tube's lid and the lid's tab are in arm L's
picture; the rest is measurement by depth, the stated sizes, moves and checks. See recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_opentube.py <episode dir>

Arm L pinches the tube's bare body lightly, under the rim, from its own side (55 degrees of tilt; the lid is not
touched). Arm R, jaws shut to one point, slides in under the tab and rises 0.3 mm at a time until the lid unsnaps;
arm L's camera, which looks down on the lid from the pinch, measures the lid after every step. Then arm R's point
waits just over the rim, arm L lets go (the lid can only finish opening once the fingers are out of its way), and both
arms leave.

From the drivers' notes, not from task.json: every pose (given from the lid's centre, which the recipe measures: the
stand is in a different place every time), the heights of the lid's top (0.9479) and of the rim (0.9458), the jaw
widths and what they read, that the tab is on arm R's side, and that the pinch must never be tightened in big steps.
"""
from __future__ import annotations

import cv2
import numpy as np

import recipe5_base as B
from recipe5_base import MM, NeedTeacher, geom, pl, rl, tilted_rot

LID_Z, RIM_Z = 0.9479, 0.9458
C4 = np.array([-0.09644, 0.42643])                 # the lid's centre in the driver's episode: its poses are given from here
L_VIEW = (np.array([-0.1363, 0.4175]) - C4, 0.954)                 # arm L, 30 degrees: its camera straight down on the lid from 0.15 m
R_VIEW = (np.array([-0.0215, 0.4353]) - C4, 0.9926)                # arm R, 60 degrees
PINCH = (np.array([-0.10004, 0.42643]) - C4, 0.93887)              # arm L's tool point at the pinch, 55 degrees
PINCH_IN = (np.array([-0.11642, 0.42643]) - C4, 0.95034)
R_READY = (np.array([-0.06824, 0.42715]) - C4, 0.9424)             # arm R's point outside the tab's end, at the height to slide in
R_UNDER = np.array([-0.08374, 0.42715]) - C4                       # under the tab
R_ROOF = (np.array([-0.08751, 0.4264]) - C4, 0.95036)              # just over the rim's side, after the unsnap
PINCH_GRIP = (9.75, 10.45, 5.0)                    # jaws on the body: width range, least first reading


class OpenTube(B.Run):
    PHASES = ["find", "measure", "pinch", "hook", "lift", "release", "verify"]

    def __init__(self, D):
        super().__init__(D)
        self.lid_r = self.dims["tube"]["lid_plate_diameter"] * MM / 2

    def at(self, off, z):
        c = np.array(self.S["lid"]["centre"])
        return [round(float(c[0] + off[0]), 5), round(float(c[1] + off[1]), 5), z]

    # ------------------------------------------------------------------ measurements
    def plate(self, k, c0):
        """The lid's top plate round c0 from arm L's depth: the bright readings at the lid's height. Points N x 3."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        gray = cv2.imread(str(self.img(k, "L")), cv2.IMREAD_GRAYSCALE)
        px, zc = cam.project(np.array([c0[0], c0[1], LID_Z]))
        if zc < 0.07 or not (0 <= px[0] < cam.w and 0 <= px[1] < cam.h):
            return np.zeros((0, 3))
        X, P = geom.cloud_near(cam, d, px[0], px[1], 150)
        m = (gray[P[:, 1], P[:, 0]] > 170) & (X[:, 2] > 0.944) & (X[:, 2] < 0.956) & (np.linalg.norm(X[:, :2] - np.asarray(c0)[:2], axis=1) < 0.016)
        return X[m]

    def lid_disc(self, k, c0):
        """The closed lid's centre (x, y), its radius as depth shows it, and the tab's direction (degrees from +x toward
        +y) and how far its end is from the centre; or None."""
        c = np.array(c0[:2], float)
        r = self.lid_r
        for _ in range(3):
            X = self.plate(k, c)
            X = X[np.abs(X[:, 2] - LID_Z) < 0.0008]
            if len(X) < 300:
                return None
            row = X[np.abs(X[:, 0] - c[0]) < 0.003]
            col = X[(np.abs(X[:, 1] - c[1]) < 0.0015) & (X[:, 0] < c[0])]
            if len(row) < 60 or len(col) < 20:
                return None
            y0, y1 = np.percentile(row[:, 1], 1), np.percentile(row[:, 1], 99)
            r = float(y1 - y0) / 2
            c = np.array([float(np.percentile(col[:, 0], 1)) + r, float(y0 + y1) / 2])       # the side away from the tab is a clean arc
        if not (self.lid_r - 0.7 * MM < r < self.lid_r + 0.5 * MM):
            return None
        rel = X[:, :2] - c
        dist = np.linalg.norm(rel, axis=1)
        tab = rel[(dist > r + 1.2 * MM) & (dist < r + 7 * MM)]
        if len(tab) < 25:
            return c, r, None, None
        m = tab.mean(axis=0)
        return c, r, float(np.degrees(np.arctan2(m[1], m[0]))), float(np.percentile(tab @ (m / np.linalg.norm(m)), 99))

    def lid_state(self, k):
        """What arm L's camera shows of the lid now: readings on the plate near its middle, and the plate's height at the
        hinge side, the middle and the tab side (None where there are too few readings)."""
        c = np.array(self.S["lid"]["centre"])
        X = self.plate(k, c)
        rel = X[:, :2] - c

        def h(x0, x1):
            m = (rel[:, 0] > x0 * MM) & (rel[:, 0] < x1 * MM) & (np.abs(rel[:, 1]) < 2 * MM)
            return float(np.median(X[m, 2])) if m.sum() >= 15 else None

        return int((np.linalg.norm(rel, axis=1) < 4.5 * MM).sum()), h(-5.5, -3.5), h(-1.0, 1.0), h(3.5, 5.5)

    # ------------------------------------------------------------------ phases
    def find(self):
        ph = "1 find the tube from the start pose"
        k = self.next_k() - 1
        names = ["tube_lid"]
        pts, who = self.points(ph, k, "L", names)
        P = None if pts["tube_lid"] is None else geom.point_at(self.cam(k, "L"), self.depth(k, "L"), *pts["tube_lid"], r=2)
        if P is None or abs(P[2] - LID_Z) > 0.004:
            self.ask_teacher(ph, k, "L", names, f"the tube_lid point is not at a lid's height ({None if P is None else round(float(P[2]), 4)})")
        self.S["rough"] = {"k": k, "xy": [float(P[0]), float(P[1])], "who": who}
        self.S["lid"] = {"centre": [float(P[0]), float(P[1])]}
        kk, r, bad = self.moves([{"arm": "L", "to": self.at(*L_VIEW), "rot": rl(tilted_rot("L", 30.0))},
                                 {"arm": "R", "to": self.at(*R_VIEW), "rot": rl(tilted_rot("R", 60.0)), "joints": True}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "the moves to the views were stopped: " + bad.get("error", ""))
        self.S["rough"]["k_view"] = kk
        self.log(ph, "tube found; both arms at their views", rough_xy=[round(float(v), 4) for v in P[:2]], who=who)

    def measure(self):
        ph = "2 measure the lid from straight above"
        k = self.S["rough"]["k_view"]
        names = ["tube_lid", "lid_tab"]
        pts, who = self.points(ph, k, "L", names)
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        P = None if pts["tube_lid"] is None else geom.point_at(cam, d, *pts["tube_lid"], r=2)
        if P is None or abs(P[2] - LID_Z) > 0.003:
            self.ask_teacher(ph, k, "L", names, "the tube_lid point is not at a lid's height")
        Ld = self.lid_disc(k, P[:2])
        if Ld is None:
            self.ask_teacher(ph, k, "L", names, "no lid-sized level disc is seen by depth at the tube_lid point")
        c, r, tab_deg, tab_end = Ld
        if tab_deg is None or abs(tab_deg - 4.5) > 9.0 or not (9.5 * MM < tab_end < 12.0 * MM):
            self.ask_teacher(ph, k, "L", names, f"the tab is not seen on arm R's side of the lid where the drivers found it (direction {tab_deg}, end {None if tab_end is None else round(tab_end / MM, 1)} mm)")
        T = None if pts["lid_tab"] is None else cam.on_plane_z(*pts["lid_tab"], LID_Z)
        if T is None or np.linalg.norm(T[:2] - (c + tab_end * np.array([np.cos(np.radians(tab_deg)), np.sin(np.radians(tab_deg))]))) > 6 * MM:
            self.ask_teacher(ph, k, "L", names, "the lid_tab point is not at the end of the tab that depth shows")
        if np.linalg.norm(c - np.array(self.S["rough"]["xy"])) > 6 * MM:
            self.ask_teacher(ph, k, "L", names, "the lid measured from above is not where the first look put it")
        self.S["lid"] = {"k": k, "centre": c.tolist(), "radius_mm": r / MM, "tab_deg": tab_deg, "tab_end_mm": tab_end / MM, "who": who}
        self.log(ph, "lid measured", centre=[round(float(v), 5) for v in c], radius_mm=round(r / MM, 2), tab_deg=round(tab_deg, 1), tab_end_mm=round(tab_end / MM, 1), who=who)

    def pinch(self):
        ph = "3 arm L pinches the tube's body under the rim"
        prog = self.S.setdefault("pinch_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "L", "grip_mm": 18}, {"arm": "L", "to": self.at((L_VIEW[0][0], 0.0), 0.962), "rot": rl(tilted_rot("L", 30.0))},
                                    {"arm": "L", "to": self.at(*PINCH_IN), "rot": rl(tilted_rot("L", 55.0)), "joints": True},
                                    {"arm": "L", "to": self.at(*PINCH), "rot": rl(tilted_rot("L", 55.0)), "speed": 0.005},
                                    {"arm": "R", "grip_mm": 0}, {"arm": "R", "to": self.at(R_READY[0], 0.96), "rot": rl(tilted_rot("R", 60.0))},
                                    {"arm": "R", "to": self.at(*R_READY), "rot": rl(tilted_rot("R", 60.0)), "speed": 0.01}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the moves to the pinch place were stopped: " + bad.get("error", ""))
            n, hh, hc, ht = self.lid_state(k)
            if n < 200 or hc is None or abs(hc - LID_Z) > 0.0006:
                raise NeedTeacher("takeover", ph, f"from the pinch place arm L's camera does not show the lid where it was ({n} readings, middle at {hc})")
            prog.update({"k": k, "n0": n, "h0": [hh, hc, ht]})
            self.save()
        if "closed" not in prog:
            k, r, bad = self.moves([{"arm": "L", "grip_mm": 11.0}, {"arm": "L", "grip_mm": 10.7}, {"wait": 0.3}, {"arm": "L", "grip_mm": 10.5}, {"wait": 0.3},
                                    {"arm": "L", "grip_mm": 10.3}, {"wait": 0.5}, {"arm": "L", "grip_mm": 10.15}, {"wait": 0.5}, {"arm": "L", "grip_mm": 10.0}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "closing the pinch was stopped: " + bad.get("error", ""))
            w, p = self.grip(r, "L")
            for g in (9.9, 9.8):                                            # never a big step: the body is squeezed out of the fingertips
                if p >= PINCH_GRIP[2]:
                    break
                k, r, bad = self.moves([{"arm": "L", "grip_mm": g}, {"wait": 0.5}])
                w, p = self.grip(r, "L")
            n, hh, hc, ht = self.lid_state(k)
            if not (PINCH_GRIP[0] <= w <= PINCH_GRIP[1]) or p < PINCH_GRIP[2] or n < 0.6 * prog["n0"] or hc is None or abs(hc - prog["h0"][1]) > 0.0004:
                raise NeedTeacher("takeover", ph, f"the pinch is not as it should be: jaws {w} mm, {p} N; lid readings {n} of {prog['n0']}, middle at {hc}")
            prog.update({"closed": k, "grip": [w, p], "n1": n, "h1": [hh, hc, ht]})
            self.save()
        self.log(ph, "tube's body pinched; lid untouched", jaws_mm=prog["grip"][0], push_N=prog["grip"][1])

    def hook(self):
        ph = "4 arm R's point in under the tab"
        k, r, bad = self.moves([{"arm": "R", "to": self.at(R_UNDER, R_READY[1]), "speed": 0.003}, {"arm": "R", "d": [0, 0, 0.0015], "frame": "world", "speed": 0.002}, {"wait": 0.3}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "sliding in under the tab was stopped: " + bad.get("error", ""))
        n, hh, hc, ht = self.lid_state(k)
        h1 = self.S["pinch_prog"]["h1"]
        if n < 0.6 * self.S["pinch_prog"]["n1"] or hc is None or abs(hc - h1[1]) > 0.0004:
            raise NeedTeacher("takeover", ph, f"the lid moved while arm R slid in under the tab (readings {n}, middle at {hc})")
        self.S["hook"] = {"k": k}
        self.log(ph, "point under the tab, 1.5 mm up, lid still")

    def lift(self):
        ph = "5 lift the tab 0.3 mm at a time until the lid unsnaps"
        prog = self.S.setdefault("lift_prog", {"steps": []})
        pp = self.S["pinch_prog"]
        while "unsnapped" not in prog:
            if len(prog["steps"]) >= 12:
                raise NeedTeacher("takeover", ph, "the tab has been raised 3.6 mm and the lid has not unsnapped")
            k, r, bad = self.moves([{"arm": "R", "d": [0, 0, 0.0003], "frame": "world", "speed": 0.001}, {"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "a lifting step was stopped: " + bad.get("error", ""))
            n, hh, hc, ht = self.lid_state(k)
            w, p = self.grip(r, "L")
            prog["steps"].append({"k": k, "n": n, "hinge": hh, "middle": hc, "tab_side": ht, "pinch_N": p})
            self.save()
            if n < 0.25 * pp["n1"]:
                prog["unsnapped"] = k
                self.save()
                break
            if hh is not None and pp["h1"][0] is not None and hh - pp["h1"][0] > 0.0006:
                raise NeedTeacher("takeover", ph, f"the lid's hinge side has risen {(hh - pp['h1'][0]) / MM:.2f} mm: the tube is coming up with the tab")
            if not (PINCH_GRIP[0] <= w <= PINCH_GRIP[1]) or p < PINCH_GRIP[2] - 1.0:
                raise NeedTeacher("takeover", ph, f"the pinch changed during the lift: jaws {w} mm, {p} N")
        self.log(ph, "lid unsnapped", steps=len(prog["steps"]), tab_raised_mm=round(1.5 + 0.3 * len(prog["steps"]), 1))

    def release(self):
        ph = "6 let the lid finish opening, and leave"
        prog = self.S.setdefault("rel_prog", {})
        if "roof" not in prog:
            cur = self.arm(self.reply(self.next_k() - 1), "R")["tool_point"]
            k, r, bad = self.moves([{"arm": "R", "to": [cur[0], cur[1], 0.952], "speed": 0.003}, {"arm": "R", "to": self.at(R_ROOF[0], 0.952), "speed": 0.003},
                                    {"arm": "R", "to": self.at(*R_ROOF), "speed": 0.002}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "arm R's move over the rim was stopped: " + bad.get("error", ""))
            prog["roof"] = k
            self.save()
        if "open" not in prog:
            k, r, bad = self.moves([{"arm": "L", "grip_mm": 10.3}, {"wait": 0.3}, {"arm": "L", "grip_mm": 10.5}, {"wait": 0.3}, {"arm": "L", "grip_mm": 20}, {"wait": 0.5},
                                    {"arm": "L", "grip_mm": 30}, {"wait": 0.3}, {"arm": "L", "d": [0, 0, -0.035], "frame": "tool", "speed": 0.01}])     # (the driver went 50 mm, to 1.5 degrees of a joint limit)
            if bad is not None:
                raise NeedTeacher("takeover", ph, "letting go was stopped: " + bad.get("error", ""))
            prog["open"] = k
            self.save()
        if "view" not in prog:
            v = self.at(*L_VIEW)
            k, r, bad = self.moves([{"arm": "R", "d": [0, 0, 0.015], "frame": "world", "speed": 0.003}, {"arm": "R", "to": self.at(*R_VIEW), "speed": 0.02},
                                    {"arm": "L", "to": [v[0], v[1], 0.964], "rot": rl(tilted_rot("L", 30.0)), "joints": True}, {"wait": 1.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "leaving was stopped: " + bad.get("error", ""))
            prog["view"] = k
            self.save()
        self.log(ph, "pinch let go, arms away")

    def verify(self):
        ph = "7 is the tube open and still in its stand?"
        k = self.S["rel_prog"]["view"]
        c = np.array(self.S["lid"]["centre"])
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        px, zc = cam.project(np.array([c[0], c[1], RIM_Z]))
        X, _ = geom.cloud_near(cam, d, px[0], px[1], 150)
        rel = X[:, :2] - c
        dist = np.linalg.norm(rel, axis=1)
        mid = X[dist < 3.0 * MM]
        covered = float(np.mean(mid[:, 2] > RIM_Z - 0.001)) if len(mid) else 1.0          # an open mouth reads deep
        ring = X[(dist > 4.6 * MM) & (dist < 6.6 * MM) & (np.abs(X[:, 2] - RIM_Z) < 0.0012)]
        ang = np.degrees(np.arctan2(ring[:, 1] - c[1], ring[:, 0] - c[0])) if len(ring) else np.zeros(0)
        sectors = int(len(set((ang // 45).astype(int)))) if len(ring) else 0
        rc = ring[:, :2].mean(axis=0) if len(ring) > 50 else None
        self.S["final"] = {"k": k, "middle_covered": covered, "rim_readings": int(len(ring)), "rim_sectors": sectors, "rim_centre_off_mm": None if rc is None else float(np.linalg.norm(rc - c) / MM)}
        self.save()
        if covered > 0.3:
            raise NeedTeacher("takeover", ph, f"the tube's mouth does not read open from above ({covered:.2f} of the middle is at lid height)")
        if len(ring) < 150 or sectors < 6:
            raise NeedTeacher("takeover", ph, f"the rim is not seen at its seated height all round ({len(ring)} readings in {sectors} of 8 directions): the tube may have moved")
        self.S["verdict"] = "done"
        self.log(ph, "mouth open, rim at its seated height all round: believed done", rim_readings=int(len(ring)), rim_sectors=sectors)


if __name__ == "__main__":
    B.main(OpenTube)
