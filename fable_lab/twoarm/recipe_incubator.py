"""The incubator recipe for the two-arm robot: the moves of the Fable driver's second, 8-command episode
(ref/incubator_fable_02.json; data/twoarm/incubator/skills.md describes them), carried to where THIS episode's
incubator stands, with a check after every stage. See recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_incubator.py <episode dir>

The small model says where the outer door's handle is in arm L's overview picture (and, once the outer door is open,
where the latch knob is). The handle bar's axis is then measured by depth; the incubator is a rigid box that stands a
little differently each time, so every position the driver used is moved by the difference between this bar's axis
and the bar's axis in the driver's episode. The driver's orientations are kept.
Stages: grip the handle and pull to 20 degrees; re-seat and pull to 50; let go and push the door to 88 from behind;
turn the latch knob a quarter turn; pull the glass door by the knob's hub to 55; let go and push it to 64+.
Only arm L moves.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

import recipe5_base as B
from recipe5_base import MM, NeedTeacher, geom

REF = json.loads((Path(__file__).resolve().parent / "ref" / "incubator_fable_02.json").read_text())
BAR_R = 0.011
BAR_GRIP = (21.0, 23.2, 40.0)            # the jaws stop at 22 mm on the handle bar with 60 N
WING_GRIP = (12.0, 17.0, 40.0)           # 14.4-15.4 mm on the knob's wing
HUB_GRIP = (14.8, 17.2, 40.0)            # 16.0 mm on the knob's hub
GLASS_TOP_Z = 1.245                      # the height at which depth shows the opened glass door's top edge (the driver's reading: 1.246)


def circle_fixed(xy, r, c0):
    c = np.array(c0, float)
    for _ in range(40):
        v = xy - c
        n = np.linalg.norm(v, axis=1)
        c = c + np.linalg.lstsq(-v / n[:, None], -(n - r), rcond=None)[0]
    return c, float(np.sqrt(np.mean((np.linalg.norm(xy - c, axis=1) - r) ** 2)))


class Incubator(B.Run):
    PHASES = ["overview", "pull_20", "pull_50", "push_outer", "knob", "pull_glass", "push_glass"]

    def __init__(self, D):
        super().__init__(D)
        self.bar_d = self.dims["outer_door"]["handle_bar_diameter"] * MM

    def shifted(self, moves):
        """The driver's moves, with every position moved to this episode's incubator."""
        d = self.S["shift"]
        out = []
        for m in moves:
            m = json.loads(json.dumps(m))
            if "to" in m:
                m["to"] = [round(m["to"][0] + d[0], 5), round(m["to"][1] + d[1], 5), m["to"][2]]
            out.append(m)
        return out

    def do(self, ph, moves, what):
        k, r, bad = self.moves(self.shifted(moves))
        if bad is not None:
            raise NeedTeacher("takeover", ph, f"{what} was stopped: " + bad.get("error", ""))
        return k, r

    def held(self, r, lim, ph, what):
        w, p = self.grip(r, "L")
        if not (lim[0] <= w <= lim[1]) or p < lim[2]:
            raise NeedTeacher("takeover", ph, f"{what}: arm L's jaws are at {w} mm with {p} N, not {lim[0]}-{lim[1]} mm with {lim[2]} N or more")

    # ------------------------------------------------------------------ measurements
    def bar_axis(self, k, uv):
        """The handle bar's axis (x, y) from arm L's depth: the readings on the bar stand well in front of the door's face;
        a circle of the bar's radius is fitted to them. Returns (axis xy, door face y, points) or None."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        P = geom.point_at(cam, d, *uv, r=3)
        if P is None:
            return None
        X, _ = geom.cloud_near(cam, d, uv[0], uv[1], 150)
        band = (X[:, 2] > P[2] - 0.04) & (X[:, 2] < P[2] + 0.04)
        near = band & (np.abs(X[:, 0] - P[0]) < 0.018) & (np.abs(X[:, 1] - P[1]) < 0.018)
        face = band & (np.abs(X[:, 0] - P[0]) > 0.03) & (np.abs(X[:, 0] - P[0]) < 0.09) & (X[:, 1] > P[1] + 0.025) & (X[:, 1] < P[1] + 0.09)
        if near.sum() < 150 or face.sum() < 150:
            return None
        c, rms = circle_fixed(X[near][:, :2], BAR_R, (P[0], P[1] + BAR_R))
        if rms > 0.0012:
            return None
        return c, float(np.median(X[face][:, 1])), int(near.sum())

    def seen_at(self, k, pts, tol):
        """Share of 3-D points at which arm L's depth picture shows a surface where the point is (within tol along the view)."""
        cam, d = self.cam(k, "L"), self.depth(k, "L")
        n = hit = 0
        for X in pts:
            px, zc = cam.project(np.asarray(X))
            ui, vi = int(round(px[0])), int(round(px[1]))
            if zc <= 0.07 or not (3 <= ui < cam.w - 3 and 3 <= vi < cam.h - 3):
                continue
            win = d[vi - 2:vi + 3, ui - 2:ui + 3]
            good = win[win > 0]
            if len(good) < 6:
                continue
            n += 1
            hit += abs(float(np.median(good)) - zc) < tol
        return (hit / n if n else 0.0), n

    # ------------------------------------------------------------------ phases
    def overview(self):
        ph = "1 overview and the handle"
        prog = self.S.setdefault("ov_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves(REF["commands"][0])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the overview pose was refused: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        pts, who = self.points(ph, k, "L", ["door_handle"])
        Bx = None if pts["door_handle"] is None else self.bar_axis(k, pts["door_handle"])
        if Bx is None:
            self.ask_teacher(ph, k, "L", ["door_handle"], "no round bar standing in front of a door face at the door_handle point")
        axis, face_y, n = Bx
        shift = axis - np.array(REF["bar_axis_xy"])
        stand_off = face_y - axis[1]
        if np.linalg.norm(shift) > 0.03 or not (0.035 < stand_off < 0.065):
            self.ask_teacher(ph, k, "L", ["door_handle"], f"the bar measured here is {np.linalg.norm(shift) / MM:.0f} mm from where the driver's stood and {stand_off / MM:.0f} mm off the door: not the handle")
        self.S["shift"] = [float(shift[0]), float(shift[1])]
        self.S["bar"] = {"k": k, "axis": axis.tolist(), "door_face_y": face_y, "points": n, "who": who}
        self.log(ph, "handle bar measured", axis=[round(float(v), 4) for v in axis], shift_mm=[round(float(v) / MM, 1) for v in shift], who=who)

    def pull_20(self):
        ph = "2 grip the handle, pull to 20 degrees"
        mv = REF["commands"][1]
        prog = self.S.setdefault("p20", {})
        if "grip" not in prog:
            k, r = self.do(ph, mv[:3], "going onto the handle")
            self.held(r, BAR_GRIP, ph, "after closing on the handle")
            prog["grip"] = self.grip(r, "L")
            self.save()
        k, r = self.do(ph, mv[3:], "the first pull")
        self.held(r, BAR_GRIP, ph, "after the pull to 20 degrees")
        self.log(ph, "door pulled to about 20 degrees, bar still in the jaws", jaws_mm=self.grip(r, "L")[0])

    def pull_50(self):
        ph = "3 re-seat, pull to 50 degrees"
        mv = REF["commands"][2]
        prog = self.S.setdefault("p50", {})
        if "seat" not in prog:
            k, r = self.do(ph, mv[:3], "re-seating the grip")
            self.held(r, BAR_GRIP, ph, "after re-seating")
            prog["seat"] = True
            self.save()
        k, r = self.do(ph, mv[3:-1], "the pull to 50 degrees")
        self.held(r, BAR_GRIP, ph, "after the pull to 50 degrees")
        self.log(ph, "door pulled to about 50 degrees, bar still in the jaws", jaws_mm=self.grip(r, "L")[0])

    def push_outer(self):
        ph = "4 let go, push the outer door open from behind"
        k, r = self.do(ph, [{"arm": "L", "grip_mm": 50}] + REF["commands"][3], "the push from behind")
        d = self.S["shift"]
        kn = np.array(REF["knob_front_centre"]) + np.array([d[0], d[1], 0.0])
        cam, dep = self.cam(k, "L"), self.depth(k, "L")
        pts, who = self.points(ph, k, "L", ["latch_knob"])
        px = cam.project(kn)[0]
        if pts["latch_knob"] is None or np.linalg.norm(px - np.array(pts["latch_knob"])) > 45:
            self.ask_teacher(ph, k, "L", ["latch_knob"], "the latch_knob point is not where the knob must be behind the opened outer door")
        P = geom.point_at(cam, dep, px[0], px[1], r=3)
        if P is None or abs(P[1] - kn[1]) > 0.006:
            raise NeedTeacher("takeover", ph, f"no knob front face by depth where it must be (reading {None if P is None else round(float(P[1]), 4)}, expected y {kn[1]:.4f}): the outer door may not be open")
        self.S["knob"] = {"k": k, "front_y": float(P[1]), "expected_y": float(kn[1]), "who": who}
        self.log(ph, "outer door pushed open; latch knob in view where it must be", knob_y_off_mm=round((float(P[1]) - kn[1]) / MM, 1), who=who)

    def knob(self):
        ph = "5 turn the latch knob"
        mv = REF["commands"][4]
        prog = self.S.setdefault("kn", {})
        if "grip" not in prog:
            k, r = self.do(ph, mv[:4], "going onto the knob")
            self.held(r, WING_GRIP, ph, "after closing on the knob's wing")
            prog["grip"] = self.grip(r, "L")
            self.save()
        k, r = self.do(ph, mv[4:], "turning the knob")
        self.log(ph, "knob turned a quarter turn (105 degrees of gripper roll)", wing_grip_mm=prog["grip"][0])

    def pull_glass(self):
        ph = "6 pull the glass door by the knob's hub"
        mv = REF["commands"][5]
        prog = self.S.setdefault("gl", {})
        if "grip" not in prog:
            k, r = self.do(ph, mv[:2], "gripping the knob's hub")
            self.held(r, HUB_GRIP, ph, "after closing on the knob's hub")
            prog["grip"] = self.grip(r, "L")
            self.save()
        if "arc1" not in prog:
            k, r = self.do(ph, mv[2:], "the glass door's pull (first part)")
            self.held(r, HUB_GRIP, ph, "during the glass door's pull: if the latch were still engaged the hub would have slipped")
            prog["arc1"] = True
            self.save()
        mv2 = REF["commands"][6]
        k, r = self.do(ph, mv2[:-2], "the glass door's pull (second part)")
        self.held(r, HUB_GRIP, ph, "at the end of the glass door's pull")
        k, r = self.do(ph, mv2[-2:], "letting go of the knob")
        self.log(ph, "glass door pulled to about 55 degrees and let go")

    def push_glass(self):
        ph = "7 push the glass door open from behind, and look"
        k, r = self.do(ph, REF["commands"][7], "the glass door's push from behind")
        d = np.array([self.S["shift"][0], self.S["shift"][1]])
        a, b = (np.array(p) + d for p in REF["outer_door_open_face"])
        outer = [np.array([*(a + (b - a) * t), z]) for t in np.linspace(0.1, 0.9, 9) for z in (1.10, 1.16, 1.22)]
        a, b = (np.array(p) + d for p in REF["glass_door_open_edge"])
        glass = [np.array([*(a + (b - a) * t), GLASS_TOP_Z]) for t in np.linspace(-0.6, 1.0, 17)]      # the pane is see-through: its top edge is what depth shows
        so, no = self.seen_at(k, outer, 0.025)
        sg, ng = self.seen_at(k, glass, 0.030)
        self.S["final"] = {"k": k, "outer_seen": so, "outer_points": no, "glass_seen": sg, "glass_points": ng}
        self.save()
        if no < 8 or so < 0.6:
            raise NeedTeacher("takeover", ph, f"the outer door is not seen standing open where the driver's stood ({so:.2f} of {no} points)")
        if ng < 8 or sg < 0.5:
            raise NeedTeacher("takeover", ph, f"the glass door is not seen standing open where the driver's stood ({sg:.2f} of {ng} points)")
        self.S["verdict"] = "done"
        self.log(ph, "both doors seen standing open: believed done", outer_seen=round(so, 2), glass_seen=round(sg, 2))


if __name__ == "__main__":
    B.main(Incubator)
