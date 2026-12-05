"""The tube round-trip recipe for the one-camera robot: data/onecam/tube/skills.md (what Fable's drivers arrived at
with the wrist colour + depth camera) written as a program. The small model says where the tube's cap, the stand's
empty hole, the rotor's hub and an empty rotor bore are in a picture; the rest is measurement, moves and checks.
See recipe_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/recipe_tube.py <episode name> [--seed N] [--force]

Stand -> rotor (seated, let go, gripper clear) -> out of the rotor -> back into the stand's hole.

From the drivers' notes, not from task.json: the rotor's shape (rotor.py); the carry at 265 mm above the bench by way
of a point 0.28 m from the arm; jaws 11.4 mm on the cap; in the rotor, stop 5 mm short and open the jaws (the tube
slides home); take it out holding the lid plate only (tool point 1.7 mm above the cap's top); the bore's axis lies
0.7 mm toward the tool's +x of the line through a seated cap's middle. From fable_03: advance 44.7 mm, not 45 (the
finger ends then stay 0.7-0.9 mm above the cone face); the held tube is not on the tool's axis (0.4 mm off there), so
measure it by depth and shift by the difference to the bore; for the take-out close the jaws centred on the seated
cap (measured with the jaws at 14 mm) and read the push before pulling. From rc_202: before lowering the tube into
the stand, bring its TIP (measured by depth) back to where it was in the jaws after the pick. fable_03's take-out grip was weak (2.8 N)
after closing 0.43 mm off-centre and 0.3 mm less deep than fable_02 (11.3 N): which of the two did it is not known,
so this recipe centres AND goes fable_02's depth, and tries once more if the push is weak.
"""
from __future__ import annotations

import numpy as np

import geom
import recipe_base
import rotor
from ctl import rot_down, rot_list
from recipe_base import MM, NeedTeacher

OVERVIEW_Q = [-1.0, 1.0864, 1.197, -0.896, 0.0, 0.0]      # the drivers' posture over the rotor (gripper tilted 45 degrees)
CARRY_H = 0.265                                           # tool height above the bench for the carry over the housing
W1_FROM_ARM = (-0.17, 0.22)                               # the carry's turning point, 0.28 m from the arm's axis
BELOW_CAP = 3.0                                           # stand grip: tool point this far below the cap's top (mm)
ABOVE_CAP = 1.7                                           # rotor grip: tool point this far above the cap's top (mm)
BORE_OFF_X = 0.7                                          # mm toward tool +x: where the bore's axis really is
JAWS = 11.4
ADVANCE = 44.7                                            # mm from the pre-insert point along the bore with the tube in the jaws
TAKE_ADVANCE = 45.0                                       # the same for the take-out grasp (fable_02's: 11.3 N; at 44.7 fable_03 got 2.8 N)


def circle_fixed(xy, r):
    """Centre of the circle of radius r nearest a set of points (they cover only the arc the camera sees): (centre, rms)."""
    c = xy.mean(axis=0) + np.array([r * 0.6, 0.0])                     # the camera sees the tool's -x side: the centre lies beyond the points
    for _ in range(40):
        v = xy - c
        n = np.linalg.norm(v, axis=1)
        c = c + np.linalg.lstsq(-v / n[:, None], -(n - r), rcond=None)[0]
    return c, float(np.sqrt(np.mean((np.linalg.norm(xy - c, axis=1) - r) ** 2)))


def rotor_rot(theta):
    """Gripper along the bore at theta, closing tangentially, camera side up and outward: columns x, y, z."""
    z = rotor.bore_axis(theta)
    y = np.array([-np.sin(theta), np.cos(theta), 0.0])
    return np.stack([np.cross(y, z), y, z], axis=1)


class Tube(recipe_base.Run):
    TASK = "tube"
    PHASES = ["first_look", "rotor_look", "stand_look", "pick", "carry", "insert", "let_go", "take_out", "carry_back", "into_stand"]

    def __init__(self, D):
        super().__init__(D)
        d = self.ep.task["known_dimensions_mm"]
        self.cap_d = d["lid_plate_diameter"]
        self.body_d = d["tube_body_diameter"]
        self.tube_len = d["tube_length"] + d["lid_above_rim"]          # tip to the cap's top
        start = self.ep.task["start"]["arm"]["tool_point"]
        self.arm_xy = np.array([start[0], start[1] - 0.25])            # the start pose is 0.25 m in front of the arm's axis

    def push(self, r):
        return r["state"]["gripper"]["finger_push_N"][0]

    def held(self, r, ph, what, min_push=7.0):
        g = r["state"]["gripper"]
        if not (JAWS - 0.2 < g["between_jaw_faces_mm"] < JAWS + 0.5) or g["finger_push_N"][0] < min_push:
            raise NeedTeacher("takeover", ph, f"{what}: the tube is not in the jaws as expected (jaws {g['between_jaw_faces_mm']} mm, push {g['finger_push_N'][0]} N)")

    # ------------------------------------------------------------------ measurements with their checks
    def tool_cloud(self, k):
        """The depth picture's readings in the tool's own frame, mm (x, y, z along the tool's axes from the tool point)."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        st = self.ep.reply(k)["state"]["arm"]
        X, _ = c.cloud(d)
        return (X - np.array(st["tool_point"])) @ np.array(st["tool_axes_columns"]) / MM

    def held_tube(self, k):
        """Where the held tube's axis is beside the tool's axis (tool x, y in mm), from a circle of the tube's radius fitted
        to the depth readings on its body 6-20 mm beyond the tool point. None if it cannot be measured."""
        L = self.tool_cloud(k)
        P = L[(L[:, 2] > 6) & (L[:, 2] < 20) & (np.hypot(L[:, 0], L[:, 1]) < 9)]
        if len(P) < 300:
            return None
        c, rms = circle_fixed(P[:, :2], self.body_d / 2)
        return None if rms > 0.25 else [float(c[0]), float(c[1])]

    def tube_tip(self, k, cap_beyond_mm):
        """Where the held tube's tip is beside the tool's axis (tool x, y in mm): a straight line through circles of the
        tube's radius fitted to its body in four slices 6-22 mm beyond the tool point, carried on to the tip (the tube's
        whole length beyond its cap's top). Within about 0.2 mm of the scoring on 14 recorded pictures; the DIFFERENCE
        between two grasps comes out within 0.1 mm. None if it cannot be measured."""
        L = self.tool_cloud(k)
        P = L[(L[:, 2] > 6) & (L[:, 2] < 22) & (np.hypot(L[:, 0], L[:, 1]) < 9)]
        zs, cs = [], []
        for a in (6.0, 10.0, 14.0, 18.0):
            q = P[(P[:, 2] >= a) & (P[:, 2] < a + 4.0)]
            if len(q) < 80:
                continue
            c, rms = circle_fixed(q[:, :2], self.body_d / 2)
            if rms < 0.25:
                zs.append(float(q[:, 2].mean()))
                cs.append(c)
        if len(zs) < 3:
            return None
        A = np.stack([np.array(zs), np.ones(len(zs))], axis=1)
        cs = np.array(cs)
        (sx, bx), (sy, by) = np.linalg.lstsq(A, cs[:, 0], rcond=None)[0], np.linalg.lstsq(A, cs[:, 1], rcond=None)[0]
        z = cap_beyond_mm + self.tube_len
        return [float(sx * z + bx), float(sy * z + by)]

    def cap_top_beyond(self, k):
        """How far beyond the tool point the cap's top is (mm), from the depth readings within 3.5 mm of the tool's axis;
        works for a tilted cap too. None if there are too few."""
        L = self.tool_cloud(k)
        z = L[(np.hypot(L[:, 0], L[:, 1]) < 3.5) & (L[:, 2] > -6) & (L[:, 2] < 6), 2]
        return float(np.median(z)) if len(z) > 150 else None

    def cap_in_jaws(self, k):
        """With the open jaws round a cap (any gripper direction): where the cap's top is along the tool (mm beyond the tool
        point) and where its disc sits across the closing direction (tool y, mm), from chords of the top's flat patch.
        None if it cannot be measured."""
        L = self.tool_cloud(k)
        P = L[(np.abs(L[:, 0]) < 9) & (np.abs(L[:, 1]) < 9.5) & (L[:, 2] > -5) & (L[:, 2] < 5)]
        if len(P) < 300:
            return None
        h, e = np.histogram(P[:, 2], bins=np.arange(-5, 5.01, 0.1))
        i = int(np.argmax(h))
        if h[i] < 150:
            return None
        zt = float(e[i] + 0.05)
        T = P[np.abs(P[:, 2] - zt) < 0.45]
        mids = []
        for x0 in np.arange(-3.0, 3.0, 1.0):                           # chords through the disc's middle part, clear of the tabs' ends
            y = T[(T[:, 0] >= x0) & (T[:, 0] < x0 + 1.0), 1]
            if len(y) < 40:
                continue
            hy, ey = np.histogram(y, bins=np.arange(-9.5, 9.51, 0.25))
            full = np.where(hy >= 0.3 * np.median(hy[hy > 0]))[0]
            runs = np.split(full, np.where(np.diff(full) > 1)[0] + 1)
            run = max(runs, key=len)
            lo, hi = ey[run[0]], ey[run[-1] + 1]
            chord = 2 * np.sqrt(max((self.cap_d / 2) ** 2 - (x0 + 0.5) ** 2, 0.0))
            if abs((hi - lo) - chord) < 1.5 and lo > -9.0 and hi < 9.0:
                mids.append((lo + hi) / 2)
        if len(mids) < 3:
            return None
        return {"beyond_mm": zt, "y_mm": float(np.median(mids)), "spread_mm": float(np.max(mids) - np.min(mids))}

    def cap(self, k, pts):
        """The standing tube's cap from the depth picture: the level patch at the pointed height. Its long axis is the tab
        line; the disc is where the patch is widest. Returns (dict or None, why)."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        if pts.get("tube_cap") is None:
            return None, "no tube_cap point"
        P = geom.point_at(c, d, *pts["tube_cap"], r=3)
        if P is None:
            return None, "no depth reading at the tube_cap point"
        h = (P[2] - self.desk) / MM
        if not (38 < h < 58):
            return None, f"the tube_cap point is {h:.1f} mm above the bench, not at the height of a cap in the stand"
        r = geom.level_patch(c, d, pts["tube_cap"], P[2] - 0.7 * MM, P[2] + 0.9 * MM, half_px=140)
        if r is None or len(r[0]) < 150:
            return None, "no level patch at the cap's height at the point"
        X = r[0]
        ctr, ax, a, b = geom.box_top(X)
        if not (self.cap_d - 1.5 < b / MM < self.cap_d + 2.5) or not (self.cap_d < a / MM < 30):
            return None, f"the patch at the point is {a / MM:.1f} x {b / MM:.1f} mm, not a {self.cap_d:.1f} mm cap with its tabs"
        s = (X[:, :2] - ctr) @ ax / MM
        t = (X[:, :2] - ctr) @ np.array([-ax[1], ax[0]]) / MM
        rows = []
        for s0 in np.arange(s.min() + 0.5, s.max() - 0.5, 0.5):       # how wide the patch is across the tab line, along it
            m = np.abs(s - s0) < 0.4
            if m.sum() > 6:
                rows.append((s0, np.percentile(t[m], 2), np.percentile(t[m], 98)))
        rows = np.array(rows)
        wide = rows[(rows[:, 2] - rows[:, 1]) > self.cap_d - 2.2]      # the disc: where the patch is nearly a cap's width
        if len(wide) < 6:
            return None, "the patch has no part as wide as the cap's disc"
        s_mid = (wide[0, 0] + wide[-1, 0]) / 2
        core = wide[np.abs(wide[:, 0] - s_mid) < 2.0]
        t_mid = float(np.median((core[:, 1] + core[:, 2]) / 2))
        width = float(np.median(core[:, 2] - core[:, 1]))
        centre = ctr + ax * s_mid * MM + np.array([-ax[1], ax[0]]) * t_mid * MM
        # the tab line: from the middle of the points beyond the disc on one side to the middle of those on the other
        rel = X[:, :2] - centre
        out = np.linalg.norm(rel, axis=1) > (self.cap_d / 2 + 1.0) * MM
        pos, neg = rel[out & (rel @ ax > 0)], rel[out & (rel @ ax < 0)]
        if len(pos) > 15 and len(neg) > 15:
            tl = pos.mean(axis=0) - neg.mean(axis=0)
            ax = tl / np.linalg.norm(tl)
        elif len(pos) > 15 or len(neg) > 15:
            tl = pos.mean(axis=0) if len(pos) > 15 else -neg.mean(axis=0)
            ax = tl / np.linalg.norm(tl)
        return {"centre": centre.tolist(), "top_z": float(np.median(X[:, 2])), "tab_line": ax.tolist(), "disc_width_mm": width, "patch_mm": [a / MM, b / MM]}, None

    def cap_between_jaws(self, k, top_z):
        """With the jaws round the cap: where the cap's disc sits across the closing direction (tool y, mm), from the depth
        readings at the cap's height between the fingers. None if it cannot be measured."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        st = self.ep.reply(k)["state"]["arm"]
        tp, R = np.array(st["tool_point"]), np.array(st["tool_axes_columns"])
        X0 = np.array([tp[0], tp[1], top_z])
        r = geom.level_patch(c, d, c.project(X0)[0], top_z - 0.7 * MM, top_z + 0.9 * MM, half_px=110)
        if r is None or len(r[0]) < 80:
            return None
        L = (r[0] - tp) @ R / MM
        m = np.abs(L[:, 0]) < 2.5                                       # a strip through the disc's middle, clear of the tabs
        if m.sum() < 25:
            return None
        lo, hi = np.percentile(L[m, 1], 2), np.percentile(L[m, 1], 98)
        if abs((hi - lo) - self.cap_d) > 1.6:
            return None
        return float((lo + hi) / 2)

    def mouth_sideways(self, k, M, theta):
        """At the pre-insert pose: how far the bore's mouth lies from where the rotor model puts it, ALONG THE RING (mm), from the
        depth picture: across the mouth the surface drops behind the cone face. Lines just above the mouth's middle (clear of the
        held tube's tip). None if no hole of a bore's width is found there."""
        c, dep = self.ep.cam(k), self.ep.depth(k)
        d = rotor.bore_axis(theta)
        y = np.array([-np.sin(theta), np.cos(theta), 0.0])
        up = -np.cross(y, d)                                            # along the cone face toward the mouth's upper side (the tool's -x)
        s = np.arange(-8.5, 8.501, 0.1)
        mids = []
        for off in (0.0, 1.0, 2.0):
            behind = []
            for si in s:
                X = M + up * off * MM + y * si * MM
                px, zc = c.project(X)
                ui, vi = int(round(px[0])), int(round(px[1]))
                z = float(dep[vi, ui]) if (0 <= vi < c.h and 0 <= ui < c.w) else 0.0
                behind.append(np.nan if z <= 0 else float((c.at_depth(px[0], px[1], z) - X) @ d) / MM)
            behind = np.array(behind)
            hole = np.where(behind > 2.0)[0]
            if len(hole) < 30:
                continue
            runs = np.split(hole, np.where(np.diff(hole) > 3)[0] + 1)
            run = min(runs, key=lambda r_: abs(s[r_].mean()))           # the hole nearest the expected middle
            if s[run[0]] <= s[0] + 0.3 or s[run[-1]] >= s[-1] - 0.3 or not (7.0 < s[run[-1]] - s[run[0]] < 12.5):
                continue
            mids.append((s[run[0]] + s[run[-1]]) / 2)
        return float(np.median(mids)) if len(mids) >= 2 else None

    # ------------------------------------------------------------------ phases
    def first_look(self):
        ph = "1 first look"
        k, r = self.ep.look()
        pts, who = self.points(ph, k, ["tube_cap"])
        c, d = self.ep.cam(k), self.ep.depth(k)
        P = None if pts["tube_cap"] is None else geom.point_at(c, d, *pts["tube_cap"], r=3)
        if P is None or not (38 < (P[2] - self.desk) / MM < 58):
            self.ask_teacher(ph, k, ["tube_cap"], "the tube_cap point is not on something at a standing cap's height")
        self.S["rough"] = {"k": k, "cap": [float(v) for v in P]}
        self.log(ph, "found the tube's cap in the stand", who=who, cap_height_mm=round((P[2] - self.desk) / MM, 1))

    def rotor_look(self):
        ph = "2 look at the rotor"
        prog = self.S.setdefault("rotor_view", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"q": OVERVIEW_Q}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "cannot reach the view over the rotor: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        names = ["rotor_centre", "free_rotor_place"]
        pts, who = self.points(ph, k, names)
        c, d = self.ep.cam(k), self.ep.depth(k)
        if pts["rotor_centre"] is None:
            self.ask_teacher(ph, k, names, "no rotor_centre point")
        H = rotor.hub(c, d, pts["rotor_centre"])
        if H is None or not (140 < (H[1] - self.desk) / MM < 160):
            self.ask_teacher(ph, k, names, "the rotor_centre point is not on a hub-sized level patch at the hub's height")
        A, z_hub, _ = H
        M = None if pts["free_rotor_place"] is None else geom.point_at(c, d, *pts["free_rotor_place"], r=6, rim=True)
        comb = rotor.phase_by_depth(c, d, A, z_hub)                    # how the rotor is turned, from depth round the ring
        if comb is not None and comb[1] >= 2.6 and comb[2] >= 12:
            phase, how = comb[0], "depth round the ring"
            P = rotor.places(c, d, A, z_hub, phase)
            # the point the small model (or teacher) gave for an empty bore is kept as a record only: how far round the ring it is from a mouth
            point_off = None if M is None else float(np.degrees(np.angle(np.exp(1j * (rotor.phase_from(A, M) - phase) * rotor.N))) / rotor.N)
        else:
            if M is None or not (48 < np.linalg.norm(M[:2] - A) / MM < 72):
                self.ask_teacher(ph, k, names, "the ring of bores cannot be read from depth, and the free_rotor_place point is not on the ring round the hub")
            phase, how, point_off = rotor.phase_from(A, M), "the free_rotor_place point", 0.0
            P = rotor.places(c, d, A, z_hub, phase)
            n0 = int(round((rotor.angle_of(A, M) - phase) / rotor.STEP)) % rotor.N
            if P[n0]["occupied"] is not False:
                self.ask_teacher(ph, k, names, "the depth picture shows a cap (or cannot tell) at the place the free_rotor_place point is on")
        far = rotor.angle_of(self.arm_xy, A)                           # the side of the rotor away from the arm
        best = None
        for p in P:
            a, b = P[(p["n"] - 1) % rotor.N], P[(p["n"] + 1) % rotor.N]
            if p["occupied"] is False and a["occupied"] is False and b["occupied"] is False:
                off = abs(np.angle(np.exp(1j * (p["theta"] - far))))
                if best is None or off < best[0]:
                    best = (off, p)
        if best is None or np.degrees(best[0]) > 25.0:
            raise NeedTeacher("takeover", ph, "no free place with both neighbours free within 25 degrees of the rotor's far side (the only places the drivers have used)")
        theta = best[1]["theta"]
        self.S["rotor"] = {"k": k, "axis": [float(A[0]), float(A[1])], "hub_top_z": z_hub, "phase_deg": float(np.degrees(phase)), "theta": float(theta), "theta_deg": float(np.degrees(theta) % 360),
                           "from_far_side_deg": float(np.degrees(best[0])), "occupied_deg": [round(float(np.degrees(p["theta"]) % 360), 1) for p in P if p["occupied"]],
                           "unknown": [p["n"] for p in P if p["occupied"] is None], "who": who, "phase_from": how,
                           "bore_point_off_deg": point_off, "ring_contrast_mm": None if comb is None else comb[1]}
        self.log(ph, "rotor measured, place chosen", **{a: (round(b, 3) if isinstance(b, float) else b) for a, b in self.S["rotor"].items() if a not in ("axis",)})

    def geometry(self):
        Ro = self.S["rotor"]
        A, th = np.array(Ro["axis"]), Ro["theta"]
        d = rotor.bore_axis(th)
        R = rotor_rot(th)
        C = rotor.cap_top(A, Ro["hub_top_z"], th) + R[:, 0] * BORE_OFF_X * MM      # a seated cap's top, on the bore's real axis
        release = C - d * (5.0 - BELOW_CAP) * MM                       # tool point 5 mm short of the stand-grip seated point
        P = release - d * 45 * MM                                      # pre-insert point
        W2 = P - d * ((self.desk + CARRY_H - P[2]) / -d[2])            # straight back along the bore up to carrying height
        W1 = np.array([self.arm_xy[0] + W1_FROM_ARM[0], self.arm_xy[1] + W1_FROM_ARM[1], self.desk + CARRY_H])
        return {"d": d, "R": R, "C": C, "release": release, "P": P, "W2": W2, "W1": W1, "mouth": rotor.mouth(A, Ro["hub_top_z"], th) + R[:, 0] * BORE_OFF_X * MM}

    def stand_look(self):
        ph = "3 measure the cap"
        P0 = np.array(self.S["rough"]["cap"])
        G = self.geometry()
        xh = G["R"][:2, 0] / np.linalg.norm(G["R"][:2, 0])
        prog = self.S.setdefault("stand_view", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"to": [round(float(P0[0]), 4), round(float(P0[1]), 4), round(float(P0[2]) + 0.072, 4)], "rot": rot_list(rot_down(xh)), "joints": True}, {"wait": 1.0}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "cannot reach the view over the stand: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        pts, who = self.points(ph, k, ["tube_cap"])
        Cp, why = self.cap(k, pts)
        if Cp is None:
            self.ask_teacher(ph, k, ["tube_cap"], "cap: " + why)
        if np.linalg.norm(np.array(Cp["centre"]) - P0[:2]) > 6 * MM:
            self.ask_teacher(ph, k, ["tube_cap"], "the cap measured here is not the one the first look found")
        ax = np.array(Cp["tab_line"])
        if ax @ xh < 0:
            ax = -ax                                                    # of the two ways along the tab line, the one that turns the wrist least on the carry
        Cp["tool_x"] = ax.tolist()
        self.S["cap"] = {"k": k, **Cp, "who": who}
        self.log(ph, "cap measured", disc_width_mm=round(Cp["disc_width_mm"], 2), patch_mm=[round(v, 1) for v in Cp["patch_mm"]], top_above_bench_mm=round((Cp["top_z"] - self.desk) / MM, 2))

    def pick(self):
        ph = "4 take the tube out of the stand"
        Cp = self.S["cap"]
        c, z = np.array(Cp["centre"]), Cp["top_z"]
        R = rot_list(rot_down(Cp["tool_x"]))
        prog = self.S.setdefault("pick_prog", {})
        if "k14" not in prog:
            k, r, bad = self.moves([{"to": [round(float(c[0]), 5), round(float(c[1]), 5), round(z + 0.027, 4)], "rot": R, "speed": 0.03}, {"grip_mm": 30},
                                    {"to": [round(float(c[0]), 5), round(float(c[1]), 5), round(z - BELOW_CAP * MM, 5)], "speed": 0.005}, {"grip_mm": 14}, {"wait": 0.4}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "going down over the cap was stopped: " + bad.get("error", ""))
            prog["k14"] = k
            self.save()
        if "k_grip" not in prog:
            off = self.cap_between_jaws(prog["k14"], z)
            mv = []
            if off is None:
                raise NeedTeacher("takeover", ph, "with the jaws at 14 mm round it, the cap could not be measured between them")
            if abs(off) > 1.6:
                raise NeedTeacher("takeover", ph, f"the cap sits {off:.2f} mm off the jaws' middle: the measured cap centre was wrong")
            if abs(off) > 0.2:
                mv.append({"d": [0, round(off * MM, 6), 0], "frame": "tool", "speed": 0.003})
            k, r, bad = self.moves(mv + [{"grip_mm": JAWS}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "closing on the cap was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after closing on the cap")
            prog["k_grip"], prog["shift_mm"], prog["pick_tool"] = k, off, r["state"]["arm"]["tool_point"]
            prog["push_N"] = self.push(r)
            self.save()
        if "k_lift" not in prog:                                        # (once only: a resumed run must not lift again)
            k, r, bad = self.moves([{"d": [0, 0, 0.030], "frame": "world", "speed": 0.005}, {"d": [0, 0, 0.025], "frame": "world", "speed": 0.01}, {"wait": 0.4}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the lift was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after the lift")
            prog["k_lift"] = k
            prog["tip_tool"] = self.tube_tip(k, -BELOW_CAP)             # the tip stood in the hole's bottom when the jaws closed
            self.save()
        k = prog["k_lift"]
        pts, who = self.points(ph, k, ["stand_hole"])                   # the hole the tube stood in must now be empty and where the tube was
        cam = self.ep.cam(k)
        hole = np.array([prog["pick_tool"][0], prog["pick_tool"][1], z - 13.8 * MM])
        if pts["stand_hole"] is None or np.linalg.norm(cam.project(hole)[0] - np.array(pts["stand_hole"])) > 30:
            self.ask_teacher(ph, k, ["stand_hole"], "the stand_hole point is not where the tube was taken from")
        self.S["pick"] = {"k": k, "tool_xy": prog["pick_tool"][:2], "cap_top_z": z, "shift_mm": prog["shift_mm"], "push_N": prog["push_N"], "who": who, "tip_tool": prog.get("tip_tool")}
        self.log(ph, "tube out of the stand", shift_mm=round(prog["shift_mm"], 2), push_N=prog["push_N"])

    def carry(self):
        ph = "5 carry to the rotor"
        G = self.geometry()
        R = rot_list(G["R"])
        prog = self.S.setdefault("carry_prog", [])
        for i, (name, X, sp) in enumerate((("W1", G["W1"], 0.02), ("W2", G["W2"], 0.02), ("P", G["P"], 0.015))):
            if i < len(prog):
                continue
            k, r, bad = self.moves([{"to": [round(float(v), 5) for v in X], "rot": R, "speed": sp}, {"wait": 0.3}])   # one stage per command, never a joints move
            if bad is not None:
                raise NeedTeacher("takeover", ph, f"the move to {name} was stopped: " + bad.get("error", ""))
            self.held(r, ph, f"at {name}")
            prog.append({"to": name, "k": k, "push_N": self.push(r)})
            self.save()
        self.S["carry"] = {"k": prog[-1]["k"], "push_N": [p["push_N"] for p in prog]}
        self.log(ph, "at the pre-insert point", push_N=self.S["carry"]["push_N"])

    def insert(self):
        ph = "6 into the rotor"
        G = self.geometry()
        k = self.S["carry"]["k"]
        prog = self.S.setdefault("insert_prog", {})
        if "side_mm" not in prog:
            pts, who = self.points(ph, k, ["free_rotor_place"])
            c = self.ep.cam(k)
            px = c.project(G["mouth"])[0]
            # kept as a record only (the small model did not learn the bores well): how far its point is from the mouth ahead
            prog["bore_point_px_off"] = None if pts["free_rotor_place"] is None else float(np.linalg.norm(px - np.array(pts["free_rotor_place"])))
            side = self.mouth_sideways(k, G["mouth"], self.S["rotor"]["theta"])
            if side is None:
                raise NeedTeacher("takeover", ph, "the depth picture shows no bore mouth ahead of the tube where the rotor's measurement put it")
            if abs(side) > 2.5:
                raise NeedTeacher("takeover", ph, f"the bore's mouth is {side:.1f} mm to the side of where the rotor's measurement put it")
            tube = self.held_tube(k)
            if tube is not None and float(np.hypot(*tube)) > 1.5:
                raise NeedTeacher("takeover", ph, f"the held tube's axis is {tube[0]:.2f}, {tube[1]:.2f} mm off the tool's axis: it is not held squarely")
            prog["side_mm"], prog["tube_mm"], prog["who"] = side, tube, who
            self.save()
        side = prog["side_mm"] or 0.0                                   # the bore, along the ring (tool y), from where the rotor model put it
        shift = side - (prog["tube_mm"][1] if prog.get("tube_mm") else 0.0)   # bring the TUBE's axis, not the tool's, onto the bore
        push0 = self.S["carry"]["push_N"][-1]
        stages = [[{"d": [0, round(shift * MM, 6), 0], "frame": "tool", "speed": 0.003}, {"d": [0, 0, 0.013], "frame": "tool", "speed": 0.005}],
                  [{"d": [0, 0, 0.016], "frame": "tool", "speed": 0.004}], [{"d": [0, 0, round((ADVANCE - 29.0) * MM, 5)], "frame": "tool", "speed": 0.003}]]
        done = prog.setdefault("stages", [])
        for i, mv in enumerate(stages):
            if i < len(done):
                continue
            k, r, bad = self.moves(mv + [{"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, f"stage {i + 1} of the insertion was stopped: " + bad.get("error", ""))
            self.held(r, ph, f"insertion stage {i + 1}")
            if abs(self.push(r) - push0) > 3.0:
                raise NeedTeacher("takeover", ph, f"the finger push changed from {push0} to {self.push(r)} N at insertion stage {i + 1}: the tube is rubbing or caught")
            done.append({"k": k, "push_N": self.push(r)})
            self.save()
        self.S["insert"] = {"k": done[-1]["k"], "side_mm": prog["side_mm"], "tube_mm": prog.get("tube_mm"), "shift_mm": shift, "push_N": [x["push_N"] for x in done], "who": prog["who"], "bore_point_px_off": prog.get("bore_point_px_off")}
        self.log(ph, "5 mm short of seated, nothing felt", bore_side_mm=prog["side_mm"], tube_mm=prog.get("tube_mm"), shift_mm=round(shift, 2), push_N=self.S["insert"]["push_N"])

    def let_go(self):
        ph = "7 let go, check, get clear"
        G = self.geometry()
        prog = self.S.setdefault("letgo_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"grip_mm": 20}, {"wait": 1.5}, {"d": [0, 0, round(-ADVANCE * MM, 5)], "frame": "tool", "speed": 0.005}, {"wait": 0.4}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "backing out after letting go was stopped: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        c, d = self.ep.cam(k), self.ep.depth(k)
        px, zc = c.project(G["C"])
        Pm = geom.point_at(c, d, px[0], px[1], r=3)
        along = None if Pm is None else float((Pm - G["C"]) @ G["d"]) / MM     # how far the surface there is from a seated cap's top, along the bore
        if along is None or abs(along) > 1.5:
            raise NeedTeacher("takeover", ph, f"after letting go the cap's top is not where a seated cap's is (off by {along} mm along the bore)")
        if "clear" not in prog:
            k2, r, bad = self.moves([{"to": [round(float(v), 5) for v in G["W2"]], "speed": 0.03}, {"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the move clear of the rotor was stopped: " + bad.get("error", ""))
            prog["clear"] = k2
            self.save()
        self.S["let_go"] = {"k": k, "cap_from_seated_mm": along, "clear_mm": float(np.linalg.norm(G["W2"] - G["release"])) / MM}
        self.log(ph, "tube seated, gripper clear", cap_from_seated_mm=round(along, 2), clear_mm=round(self.S["let_go"]["clear_mm"], 0))

    def take_out(self):
        ph = "8 take the tube out of the rotor"
        G = self.geometry()
        side = self.S["insert"]["side_mm"] or 0.0
        P = G["P"] + G["R"][:, 1] * side * MM
        prog = self.S.setdefault("out_prog", {})
        if "k14" not in prog:                                           # on the bore's line (not the line shifted for the held tube)
            k, r, bad = self.moves([{"to": [round(float(v), 5) for v in P], "rot": rot_list(G["R"]), "speed": 0.03}, {"grip_mm": 20},
                                    {"d": [0, 0, 0.035], "frame": "tool", "speed": 0.01}, {"d": [0, 0, round((TAKE_ADVANCE - 35.0) * MM, 5)], "frame": "tool", "speed": 0.003},
                                    {"grip_mm": 14}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "going back for the tube was stopped: " + bad.get("error", ""))
            prog["k14"] = k
            self.save()
        while "k_grip" not in prog:
            m = self.cap_in_jaws(prog["k14"])
            if m is None or not (0.8 < m["beyond_mm"] < 3.0):
                raise NeedTeacher("takeover", ph, f"with the jaws at 14 mm round the seated cap, its top could not be measured where it should be ({m})")
            if abs(m["y_mm"]) > 1.5:
                raise NeedTeacher("takeover", ph, f"the seated cap sits {m['y_mm']:.2f} mm off the jaws' middle")
            mv = [{"d": [0, round(m["y_mm"] * MM, 6), 0], "frame": "tool", "speed": 0.003}] if abs(m["y_mm"]) > 0.15 else []
            k, r, bad = self.moves(mv + [{"grip_mm": JAWS}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "closing on the seated cap was stopped: " + bad.get("error", ""))
            prog.setdefault("tries", []).append({"k14": prog["k14"], "cap": m, "k": k, "push_N": self.push(r), "jaws_mm": r["state"]["gripper"]["between_jaw_faces_mm"]})
            # The jaws stop at 11.42-11.52 mm on a seated cap and the push for a command of 11.4 is 11.2 N at 11.52, 7.5 at
            # 11.48 (rc_207), 2.4-2.8 at 11.43 (fable_03, rc_208). WHY the cap is sometimes 0.1 mm "narrower" is not known
            # (the tube turns about its own axis as it slides home). Commanding less does NOT set the push as a rigid
            # stop would: in rc_208 commands of 11.32, 11.24, 11.20 moved the jaws to 11.35, 11.28, 11.25 and the push
            # only from 2.3 to 3.4, 4.1, 4.4 N (the teacher saw the same in rc_207). It is still done, because 4.4 N held
            # the tube squarely through the whole return in rc_208, as 6.7 N did in rc_207: from 4 N on, pull, and check
            # the POSE by depth. This is the weakest step of the recipe.
            for _ in range(3):
                g = r["state"]["gripper"]
                if not (1.5 <= g["finger_push_N"][0] < 9.0):
                    break
                w = round(max(g["between_jaw_faces_mm"] - 10.5 / 93.0, JAWS - 0.2), 3)
                k, r, bad = self.moves([{"grip_mm": w}, {"wait": 0.5}])
                if bad is not None:
                    raise NeedTeacher("takeover", ph, "tightening the grip on the seated cap was stopped: " + bad.get("error", ""))
                prog["tries"][-1].setdefault("tightened", []).append({"to_mm": w, "k": k, "push_N": self.push(r), "jaws_mm": r["state"]["gripper"]["between_jaw_faces_mm"]})
                self.save()
            if self.push(r) < 4.0 and len(prog["tries"]) < 2:           # a weak grip: open, look again, centre again, close again (once)
                k, r, bad = self.moves([{"grip_mm": 14}, {"wait": 1.0}])
                prog["k14"] = k
                self.save()
                continue
            self.held(r, ph, "after closing on the seated cap", min_push=4.0)   # the push is read here, before any pull
            prog["k_grip"], prog["push_N"], prog["cap"] = k, self.push(r), m
            self.save()
        if "k_out" not in prog:
            k, r, bad = self.moves([{"d": [0, 0, -0.012], "frame": "tool", "speed": 0.003}, {"d": [0, 0, round(-(TAKE_ADVANCE - 12.0) * MM, 5)], "frame": "tool", "speed": 0.005}, {"wait": 0.4}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "pulling the tube out was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after pulling the tube out", min_push=4.0)
            tip = self.tube_tip(k, prog["cap"]["beyond_mm"])            # is it held squarely? (within about 2 degrees of the tool's axis)
            if tip is None or float(np.hypot(*tip)) > 1.5:
                raise NeedTeacher("takeover", ph, f"after pulling the tube out its tip is not within 1.5 mm of the tool's axis ({tip}): it is not held squarely")
            prog["k_out"], prog["tip_after_pull"] = k, tip
            self.save()
        k, r = prog["k_out"], self.ep.reply(prog["k_out"])
        self.S["take_out"] = {"k": k, "push_N": [prog["push_N"], self.push(r)], "cap": prog["cap"], "tries": len(prog["tries"])}
        self.log(ph, "tube out of the rotor", push_N=self.S["take_out"]["push_N"], cap_beyond_mm=round(prog["cap"]["beyond_mm"], 2), cap_side_mm=round(prog["cap"]["y_mm"], 2))

    def carry_back(self):
        ph = "9 carry back to the stand"
        G = self.geometry()
        Pk = self.S["pick"]
        above = [Pk["tool_xy"][0], Pk["tool_xy"][1], Pk["cap_top_z"] + 0.057]
        prog = self.S.setdefault("back_prog", [])
        stages = (("W2", {"to": [round(float(v), 5) for v in G["W2"]], "speed": 0.02}), ("W1", {"to": [round(float(v), 5) for v in G["W1"]], "speed": 0.02}),
                  ("above the stand", {"to": [round(float(v), 5) for v in above], "rot": rot_list(rot_down(self.S["cap"]["tool_x"])), "speed": 0.02}))
        for i, (name, mv) in enumerate(stages):
            if i < len(prog):
                continue
            k, r, bad = self.moves([mv, {"wait": 0.3}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, f"the move to {name} was stopped: " + bad.get("error", ""))
            self.held(r, ph, f"at {name}", min_push=4.0)
            if abs(self.push(r) - self.S["take_out"]["push_N"][1]) > 2.5:
                raise NeedTeacher("takeover", ph, f"the finger push changed from {self.S['take_out']['push_N'][1]} to {self.push(r)} N on the way to {name}")
            prog.append({"to": name, "k": k, "push_N": self.push(r)})
            self.save()
        self.S["carry_back"] = {"k": prog[-1]["k"], "push_N": [p["push_N"] for p in prog]}
        self.log(ph, "above the stand's hole", push_N=self.S["carry_back"]["push_N"])

    def into_stand(self):
        ph = "10 back into the stand"
        Pk = self.S["pick"]
        z_end = Pk["cap_top_z"] + (ABOVE_CAP + 0.5) * MM                # 0.5 mm above the height that would press the tube on the hole's bottom
        prog = self.S.setdefault("stand_prog", {})
        if "k" not in prog:
            # The tube sits differently in the jaws after the rotor (rc_202: its tip 1.1 mm from where it was, and it went
            # into the hole tilted 3.8 degrees). Bring the TIP back over the hole's bottom: shift by the difference between
            # where the tip is in the tool's frame now and where it was right after the pick.
            ka = self.S["carry_back"]["k"]
            tip0, tip1 = Pk.get("tip_tool"), self.tube_tip(ka, self.S["take_out"]["cap"]["beyond_mm"])
            sh = np.zeros(2) if (tip0 is None or tip1 is None) else np.array(tip0) - np.array(tip1)
            if np.linalg.norm(sh) > 2.5:
                raise NeedTeacher("takeover", ph, f"the tube's tip is {np.linalg.norm(sh):.1f} mm from where it was in the jaws after the pick: it is not held squarely")
            Rk = np.array(self.ep.reply(ka)["state"]["arm"]["tool_axes_columns"])
            w = (Rk[:, 0] * sh[0] + Rk[:, 1] * sh[1]) * MM
            xy = [round(Pk["tool_xy"][0] + float(w[0]), 5), round(Pk["tool_xy"][1] + float(w[1]), 5)]
            prog["tip_shift_mm"], prog["tip_measured"] = sh.tolist(), not (tip0 is None or tip1 is None)
            # A tube that leans ACROSS the jaws (the tip more than 0.7 mm off in the closing direction: rc_202 1.09, rc_206
            # 1.39; the four good returns 0.02-0.36) is forced straight by the hole while the jaws hold its lid: in rc_206 the
            # lid came unlatched and sprang open on release. Such a tube is let go 5 mm short and drops home by itself (as
            # fable_03's driver did with a tilted tube, and as every tube does in the rotor).
            # Since rc_207 every tube is let go above the bottom (three teachers in a row did or advised it): 4 mm short.
            short = 5.0 if abs(sh[1]) > 0.7 else 4.0
            prog["released_short_mm"] = short
            z_end = z_end + short * MM
            self.save()
            k, r, bad = self.moves([{"to": [xy[0], xy[1], round(Pk["cap_top_z"] + 0.057, 5)], "speed": 0.003},
                                    {"d": [0, 0, -0.025], "frame": "world", "speed": 0.005}, {"d": [0, 0, -0.015], "frame": "world", "speed": 0.004},
                                    {"to": [xy[0], xy[1], round(z_end, 5)], "speed": 0.003}, {"wait": 0.3}])
            short = prog["released_short_mm"]
            if bad is not None:
                raise NeedTeacher("takeover", ph, "lowering the tube into the stand was stopped: " + bad.get("error", ""))
            g = r["state"]["gripper"]
            if g["finger_push_N"][0] < self.S["carry_back"]["push_N"][-1] - 3.0:
                # The push fell during the lowering: the tube met the hole and slid in the jaws (rc_202, where the teacher
                # found it 1.2 mm above seated and simply let go). Measure before deciding: if the cap's top is within 2 mm of
                # its height before the pick the tube is in the hole, and letting go is right; the check below still judges it.
                m = self.cap_top_beyond(k)
                top = None if m is None else r["state"]["arm"]["tool_point"][2] - m * MM
                prog["weak_push"] = {"push_N": g["finger_push_N"][0], "jaws_mm": g["between_jaw_faces_mm"], "cap_above_before_mm": None if top is None else (top - Pk["cap_top_z"]) / MM}
                self.save()
                if top is None or abs(top - Pk["cap_top_z"]) > (2.0 + short) * MM:
                    raise NeedTeacher("takeover", ph, f"lowered into the stand: the push fell to {g['finger_push_N'][0]} N and the cap's top is not within 2 mm of where it stood ({prog['weak_push']['cap_above_before_mm']})")
            k, r, bad = self.moves([{"grip_mm": 25}, {"wait": 1.5}, {"to": [Pk["tool_xy"][0], Pk["tool_xy"][1], round(Pk["cap_top_z"] + 0.072, 4)], "speed": 0.02}, {"wait": 0.8}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "moving up after letting go was stopped: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        pts, who = self.points(ph, k, ["tube_cap"])
        Cp, why = self.cap(k, pts)
        if Cp is None:
            self.ask_teacher(ph, k, ["tube_cap"], "cap after the return: " + why)
        dz = (Cp["top_z"] - Pk["cap_top_z"]) / MM
        dxy = float(np.linalg.norm(np.array(Cp["centre"]) - np.array(self.S["cap"]["centre"]))) / MM
        if abs(dz) > 0.8 or dxy > 1.5:
            raise NeedTeacher("takeover", ph, f"the cap is {dz:.2f} mm higher and {dxy:.2f} mm away from where it stood before the pick: the tube is not fully back in its hole")
        self.S["verdict"] = "done"
        self.S["into_stand"] = {"k": k, "cap_higher_mm": dz, "cap_moved_mm": dxy, "who": who, "tip_shift_mm": prog.get("tip_shift_mm"), "tip_measured": prog.get("tip_measured"), "weak_push": prog.get("weak_push"), "released_short_mm": prog.get("released_short_mm")}
        self.log(ph, "tube back in the stand: believed done", cap_higher_mm=round(dz, 2), cap_moved_mm=round(dxy, 2))


if __name__ == "__main__":
    recipe_base.main(Tube, "tube")
