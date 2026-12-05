"""The pipette-attaching recipe for the two-arm robot: data/twoarm/attach_pipette/skills.md and notes.md (what Fable's
driver arrived at with the two wrist cameras, CHECKED once) written as a program. The small model says where the
wrapper's lip and the controller's handle are in a picture; the rest is measurement by depth, the stated sizes, moves
and checks. See recipe5_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/recipe_attach.py <episode dir>

Arm L holds the wrapped pipette by its sleeve; arm R takes the end piece off by its lip, helps pull the pipette out of
the rack's clip, fetches the controller and pushes its nose down the pipette's own axis over the mouthpiece end; arm
L then pulls the sleeve off down the pipette and drops it. Arm L's camera measures the wrapped pipette in the rack,
the bare mouthpiece end before the nose comes, and at the end the pipette hanging from the nose.

From the driver's notes, not from task.json: every pose (given from the wrapper's top end, which the recipe measures:
the rack stands a few millimetres differently every time), the 30-degree lean, that the mouthpiece end is 12 mm below
the wrapper's top, the grips (the end piece came off with arm L closed hard on the sleeve and arm R closed fully on
the lip: the one way that has worked; the light grip of 10.5 mm for everything after), the nose's rim from arm R's
tool point for the handle grip at z 1.15, and that arm R must stay exactly in its own plane near its axis (a sideways
error is corrected with arm L).
"""
from __future__ import annotations

import numpy as np

import recipe5_base as B
import recipe_transfer as T
from recipe5_base import MM, NeedTeacher, geom, pl, rl, tilted_rot
from recipe_incubator import circle_fixed

A = np.array([0.5, 0.0, 0.8660254])                # the pipette's axis, tip to mouthpiece, in the rack and in arm L's hold
T0 = np.array([-0.0408, 0.4272, 1.2466])           # the wrapper's top-end centre in the driver's episode
Z_L, Z_R = 1.1714, 1.1428                          # heights of the two holds on the sleeve
END_BELOW = 0.012                                  # the mouthpiece end below the wrapper's top, along the axis
RIM = np.array([-0.0845, 0.0015, 0.0655])          # arm R's tool point -> the middle of the nose's rim, arm R level pointing along -x
Y_RIM = 0.42 + RIM[1]
AZ = 30.1                                          # the stand from arm R's axis, degrees from +y toward +x
SLEEVE_GRIP = (9.75, 11.2, 6.0)
NOSE_R, NOSE_SLOPE = 0.013, 0.13                    # the nose's cone: radius at its opening, and how much it narrows per metre going back (13 mm -> 8 mm over 38 mm)
RAKE = 0.082                                       # the handle's back face: metres further out per metre of height (0.339 at z 1.137, 0.345 at z 1.21)
AX_R = T.AX_R


def lvL(p, speed=None):
    m = T.level_L(p)
    if speed is not None:
        m.pop("joints")
        m["speed"] = speed
    return m


def lvR(p, speed=None):
    """Arm R level at p, pointing away from its own axis, camera on top."""
    az = float(np.degrees(np.arctan2(p[0] - AX_R[0], p[1] - AX_R[1])))
    m = {"arm": "R", "to": pl(p), "rot": rl(T.rot_R(az))}
    m.update({"joints": True} if speed is None else {"speed": speed})
    return m


class Attach(B.Run):
    PHASES = ["look", "hold", "end_piece", "unrack", "carry", "controller", "mate", "sleeve", "verify"]

    def __init__(self, D):
        super().__init__(D)
        self.handle_w = self.dims["controller"]["handle_width_thin_side"] * MM
        self.r_wrap = self.dims["wrapper"]["outer_diameter"] * MM / 2
        self.r_body = self.dims["pipette"]["body_outer_diameter"] * MM / 2
        self.r_mouth = self.dims["pipette"]["mouthpiece_end_diameter"] * MM / 2
        self.pip_len = self.dims["pipette"]["length"] * MM

    held = T.Transfer.held
    handle_face = T.Transfer.handle_face

    def hold_ok(self, r, arm, ph, what):
        """The light hold on the sleeve: jaws stopped on the paper (about 10-11 mm) and pushing. The paper's push at a given
        width varies from one grip to the next (4 to 21 N at 10.5-10.7 mm): a light reading is answered by closing a little
        further, down to 10.0 mm (the driver's own tightest light grip; the pipette inside is 9.6), not by giving up."""
        w, p = self.grip(r, arm)
        for g in (10.2, 10.0):
            if p >= SLEEVE_GRIP[2] or not (SLEEVE_GRIP[0] <= w <= SLEEVE_GRIP[1]):
                break
            k, r, bad = self.moves([{"arm": arm, "grip_mm": g}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, f"{what}: tightening arm {arm}'s hold was stopped: " + bad.get("error", ""))
            w, p = self.grip(r, arm)
            self.log(ph, f"arm {arm}'s hold read light: closed to {g} mm", jaws_mm=w, push_N=p)
        if not (SLEEVE_GRIP[0] <= w <= SLEEVE_GRIP[1]) or p < SLEEVE_GRIP[2]:
            raise NeedTeacher("takeover", ph, f"{what}: arm {arm}'s jaws are at {w} mm with {p} N: the sleeve is not held as it should be")
        return r

    # ------------------------------------------------------------------ measurements
    def rod_fit(self, k, c, P0, s0, s1, r, search, a=None):
        """A rod of radius r along A near the line through P0, between s0 and s1 (m) along it, from camera c's depth: a
        circle of that radius fitted to the readings, seen along the rod. Returns (a point of the fitted axis level with
        P0 along the rod, rms, readings) or None."""
        a = A if a is None else np.asarray(a, float)                       # the rod's direction (default: the 30-degree lean of the rack and of arm L's level hold)
        cam, d = self.cam(k, c), self.depth(k, c)
        px, zc = cam.project(P0 + a * (s0 + s1) / 2)
        if zc < 0.05:
            return None
        X, _ = geom.cloud_near(cam, d, px[0], px[1], 330)
        if len(X) < 100:
            return None
        e1 = np.array([0, 1.0, 0])
        e2 = np.cross(a, e1)
        rel = X - P0
        along = rel @ a
        q = np.stack([rel @ e1, rel @ e2], axis=1)
        m = (along > s0) & (along < s1) & (np.linalg.norm(q, axis=1) < search + r)
        if m.sum() < 80:
            return None
        v = cam.p - P0
        vq = np.array([v @ e1, v @ e2])
        vq = vq / np.linalg.norm(vq)
        # the rod is the nearest thing to the camera in that tube: start from the readings nearest the camera
        t = q[m] @ vq
        front = q[m][t > np.percentile(t, 100 - 100 * min(1.0, 400 / m.sum())) - 2 * r]
        cq = np.median(front, axis=0) - vq * r * 0.6
        for _ in range(3):
            sel = m & (np.abs(np.linalg.norm(q - cq, axis=1) - r) < 2.5 * MM)
            if sel.sum() < 60:
                return None
            cq, rms = circle_fixed(q[sel], r, cq)
        return P0 + e1 * cq[0] + e2 * cq[1], rms, int(sel.sum())

    def rod_seen(self, k, c, P0, s0, s1, r, a=None):
        """Readings on the camera's side of a rod of radius r along A through P0, between s0 and s1 (m): (readings, median
        error of their distance from the axis, median sideways (y) offset) or None."""
        a = A if a is None else np.asarray(a, float)                       # the rod's direction (default: the 30-degree lean of the rack and of arm L's level hold)
        cam, d = self.cam(k, c), self.depth(k, c)
        err, side = [], []
        for s in np.arange(s0, s1, 0.004):
            C = P0 + a * s
            v = cam.p - C
            v = v - a * (v @ a)
            px, zc = cam.project(C + r * v / np.linalg.norm(v))
            if zc < 0.07 or not (4 <= px[0] < cam.w - 4 and 4 <= px[1] < cam.h - 4):
                continue
            P = geom.point_at(cam, d, px[0], px[1], r=1)
            if P is None:
                continue
            w = P - P0
            err.append(float(np.linalg.norm(w - a * (w @ a))) - r)
            side.append(float(P[1] - C[1]))
        if len(err) < 6:
            return None
        return len(err), float(np.median(np.abs(err))), float(np.median(side))

    def rod_width(self, k, c, P0, s0, s1, a=None):
        """How thick is the rod along A through P0, between s0 and s1 (m)? Counted across it in camera c's depth picture
        (a bare pipette is 9.6 mm, a wrapped one 14). Returns (places measured, median width in m) or None."""
        a = A if a is None else np.asarray(a, float)                       # the rod's direction (default: the 30-degree lean of the rack and of arm L's level hold)
        cam, d = self.cam(k, c), self.depth(k, c)
        out = []
        for s in np.arange(s0, s1, 0.008):
            C = P0 + a * s
            p0, z0 = cam.project(C)
            p1, _ = cam.project(C + a * 0.01)
            if z0 < 0.07:
                continue
            t = (p1 - p0) / np.linalg.norm(p1 - p0)
            n = np.array([-t[1], t[0]])
            zs = []
            for j in range(-70, 71):
                ui, vi = int(round(p0[0] + n[0] * j)), int(round(p0[1] + n[1] * j))
                if not (0 <= ui < cam.w and 0 <= vi < cam.h) or d[vi, ui] <= 0:
                    continue
                w = cam.at_depth(ui, vi, float(d[vi, ui])) - P0
                if np.linalg.norm(w - a * (w @ a)) < 0.014:
                    zs.append(float(d[vi, ui]))
            if len(zs) >= 3:
                out.append(len(zs) * float(np.median(zs)) / cam.f)
        return (len(out), float(np.median(out))) if len(out) >= 4 else None

    def nose_fit(self, k, O0, lean0_deg):
        """The controller's nose from arm L's depth: a cone of the stated sizes (26 mm across at its opening, narrowing
        going back) fitted to the readings on its outside. O0: where the opening's middle is expected; lean0: the axis's
        expected lean from straight down. Returns (opening's middle, axis pointing OUT of the nose, rms, readings) or None.
        The taper is too gentle to say by itself where ALONG its axis the cone sits (1 mm of radius is 8 mm along), so that
        is taken from where the readings end: the cone's outside stops at the opening."""
        from scipy.optimize import least_squares
        cam, dep = self.cam(k, "L"), self.depth(k, "L")

        def axis(th, ph):
            return np.array([-np.sin(th) * np.cos(ph), -np.sin(th) * np.sin(ph), -np.cos(th)])

        def resid(q, X):
            n = axis(q[3], q[4])
            d = X - q[:3]
            t = -(d @ n)
            return np.linalg.norm(d + np.outer(t, n), axis=1) - (NOSE_R - NOSE_SLOPE * t), t

        px, zc = cam.project(np.asarray(O0) - axis(np.radians(lean0_deg), 0) * 0.015)
        if zc < 0.07 or not (0 <= px[0] < cam.w and 0 <= px[1] < cam.h):
            return None
        X, _ = geom.cloud_near(cam, dep, px[0], px[1], 260)
        q = np.array([*O0, np.radians(lean0_deg), 0.0])
        for tol in (0.007, 0.004, 0.0025, 0.0015, 0.0015):
            r, t = resid(q, X)
            m = (np.abs(r) < tol) & (t > 0.002) & (t < 0.032)
            if m.sum() < 300:
                return None
            Xs = X[m]
            n0 = axis(q[3], q[4])
            O_a = q[:3].copy()
            e1 = np.array([0.0, 1.0, 0.0])
            e2 = np.cross(n0, e1)

            def res4(v):                                                    # the axis moves sideways and turns; it does not slide along itself
                return resid(np.array([*(O_a + e1 * v[0] + e2 * v[1]), v[2], v[3]]), Xs)[0]

            v = least_squares(res4, np.array([0.0, 0.0, q[3], q[4]]), loss="soft_l1", f_scale=0.0005).x
            q = np.array([*(O_a + e1 * v[0] + e2 * v[1]), v[2], v[3]])
            r, t = resid(q, X)
            edge = t[(np.abs(r) < max(0.001, 0.6 * tol)) & (t > -0.02) & (t < 0.03)]
            if len(edge) < 200:
                return None
            q[:3] = q[:3] - axis(q[3], q[4]) * float(np.percentile(edge, 1.0))     # the opening is where the cone's readings end
        r, t = resid(q, X)
        m = (np.abs(r) < 0.0015) & (t > 0.002) & (t < 0.032)
        if m.sum() < 300:
            return None
        return q[:3], axis(q[3], q[4]), float(np.sqrt(np.mean(r[m] ** 2))), int(m.sum())

    def top(self):
        return np.array(self.S["wrapper"]["top"])

    def axis_at(self, z):
        t = self.top()
        return t + A * (z - t[2]) / A[2]

    # ------------------------------------------------------------------ phases
    def look(self):
        ph = "1 measure the wrapped pipette in its rack (arm L's camera)"
        prog = self.S.setdefault("look_prog", {})
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "R", "to": [0.15, 0.42, 1.22], "rot": rl(tilted_rot("R", 45.0)), "joints": True},
                                    {"arm": "L", "to": [-0.25, 0.42, 1.25], "rot": rl(tilted_rot("L", 60.0)), "joints": True},
                                    {"arm": "L", "to": [-0.123, 0.42, 1.245], "rot": rl(tilted_rot("L", 75.0)), "joints": True}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the look moves were stopped: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        names = ["wrapper_lip"]
        pts, who = self.points(ph, k, "L", names)
        if pts["wrapper_lip"] is None:
            self.ask_teacher(ph, k, "L", names, "no wrapper_lip point")
        fit = self.rod_fit(k, "L", T0, -0.075, -0.004, self.r_wrap, 0.024)       # the rack stands up to 8 mm either way from its place, and the driver's own stood off it too
        if fit is None or fit[1] > 1.2 * MM:
            self.ask_teacher(ph, k, "L", names, f"no wrapper-thick rod leaning 30 degrees is seen by depth near where the rack holds it ({None if fit is None else round(fit[1] / MM, 2)})")
        P, rms, n = fit
        top = P + A * (T0[2] - P[2]) / A[2]                                 # the rack's height does not change: the top end is at the driver's height
        px, _ = self.cam(k, "L").project(top + A * 0.0065)                 # the lip's middle
        off = float(np.linalg.norm(px - np.array(pts["wrapper_lip"])))
        shift = top - T0
        if off > 45.0:
            self.ask_teacher(ph, k, "L", names, f"the wrapper_lip point is {off:.0f} px from the lip of the pipette measured by depth")
        if np.abs(shift[:2]).max() > 0.020:
            self.ask_teacher(ph, k, "L", names, f"the wrapped pipette measures {np.round(shift / MM, 1).tolist()} mm from where the driver's stood")
        self.S["wrapper"] = {"k": k, "top": top.tolist(), "shift_mm": (shift / MM).tolist(), "rms_mm": rms / MM, "readings": n, "lip_px_off": off, "who": who}
        self.log(ph, "wrapped pipette measured", top=[round(v, 4) for v in top], shift_mm=[round(v, 1) for v in shift / MM], rms_mm=round(rms / MM, 2), lip_px_off=round(off, 1), who=who)

    def hold(self):
        ph = "2 arm L onto the sleeve, arm R's fingers to the lip"
        top = self.top()
        pL = self.axis_at(Z_L) + np.array([0.003, 0, 0])
        k, r, bad = self.moves([lvL([-0.2, 0.42, 1.3]), {"arm": "L", "grip_mm": 40}, lvL(pL + np.array([-0.0623, 0, 0]), 0.02),
                                lvR([0.12, 0.42, 1.38]), {"arm": "R", "grip_mm": 40}, lvR(top + np.array([0.0638, 0, 0.0094]), 0.02),
                                lvL(pL, 0.01), lvR(top + np.array([0.0078, 0, 0.0054]), 0.01), {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "the moves onto the wrapped pipette were stopped: " + bad.get("error", ""))
        self.S["hold"] = {"k": k, "pL": pL.tolist()}
        self.log(ph, "arm L round the sleeve, arm R's fingers either side of the lip")

    def end_piece(self):
        ph = "3 end piece off"
        prog = self.S.setdefault("end_prog", {})
        top = self.top()
        if "k" not in prog:
            k, r, bad = self.moves([{"arm": "L", "grip_mm": 8}, {"arm": "R", "grip_mm": 0}, {"wait": 0.5},
                                    {"arm": "R", "d": [0.08, 0, 0.01], "frame": "world", "speed": 0.02}, {"arm": "R", "grip_mm": 40},
                                    {"arm": "L", "grip_mm": 11}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "taking the end piece off was stopped: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        E = top - A * END_BELOW
        bare = self.rod_seen(k, "L", E, -0.044, -0.004, self.r_mouth)        # the bare pipette above the sleeve's top edge (4.0-4.8 mm; the wrapper was 7)
        gone = self.rod_seen(k, "L", top, -0.040, -0.004, self.r_wrap)
        if bare is None or bare[1] > 1.6 * MM:
            raise NeedTeacher("takeover", ph, f"arm L's depth does not show a bare pipette where the end piece was (bare {bare}, wrapped {gone})")
        self.S["end_piece"] = {"k": k, "bare": bare, "as_wrapped": gone}
        self.log(ph, "end piece off: the bare mouthpiece end shows", readings=bare[0], off_axis_mm=round(bare[1] / MM, 2))

    def unrack(self):
        ph = "4 out of the rack's clip with both arms"
        prog = self.S.setdefault("unrack_prog", {})
        top = self.top()
        if "k" not in prog:
            pR = self.axis_at(Z_R) - np.array([0.003, 0, 0])
            k, r, bad = self.moves([lvR(top + np.array([0.0908, -0.0011, Z_R - T0[2]])), lvR(pR, 0.01), {"arm": "R", "grip_mm": 10.5}, {"arm": "L", "grip_mm": 10.5}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "arm R's move onto the sleeve was stopped: " + bad.get("error", ""))
            self.hold_ok(r, "L", ph, "before the pull")
            self.hold_ok(r, "R", ph, "before the pull")
            prog["k"] = k
            self.save()
        if "out" not in prog:
            k, r, bad = self.moves([{"both": {"L": {"d": [0, -0.04, 0], "frame": "world"}, "R": {"d": [0, -0.04, 0], "frame": "world"}}, "speed": 0.004}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the pull out of the clip was stopped: " + bad.get("error", ""))
            prog["out"] = k
            self.save()
            self.hold_ok(r, "L", ph, "after the pull")                      # arm R lets go next: only arm L's hold matters from here
        self.log(ph, "pipette out of the clip, held by both arms through the sleeve")

    def carry(self):
        ph = "5 arm L carries the pipette up to where the nose will come"
        prog = self.S.setdefault("carry_prog", {})
        if "k" not in prog:
            self.hold_ok(self.reply(self.next_k() - 1), "L", ph, "before arm R lets go")
            k, r, bad = self.moves([{"arm": "R", "grip_mm": 40}, {"arm": "R", "d": [0.1, 0, 0], "frame": "world", "speed": 0.02},
                                    {"arm": "L", "to": [0.03, 0.387, 1.30], "speed": 0.01}, lvL([0.09, Y_RIM, 1.365], 0.01), {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the carry was stopped: " + bad.get("error", ""))
            self.hold_ok(r, "L", ph, "after the carry")
            prog["k"] = self.next_k() - 1                                   # (the picture after any tightening)
            self.save()
        k = prog["k"]
        tool = np.array(self.arm(self.reply(k), "L")["tool_point"])
        E = tool + (self.top() - A * END_BELOW) - np.array(self.S["hold"]["pL"])         # the mouthpiece end, carried with the grip
        fit = self.rod_fit(k, "L", E, -0.026, -0.002, self.r_mouth, 0.008)
        if fit is None or fit[1] > 1.0 * MM:
            raise NeedTeacher("takeover", ph, f"arm L's depth does not show the bare mouthpiece end where the grip carries it ({None if fit is None else round(fit[1] / MM, 2)})")
        off = fit[0] - E
        if np.linalg.norm(off) > 5 * MM:
            raise NeedTeacher("takeover", ph, f"the mouthpiece end is {np.round(off / MM, 1).tolist()} mm from where the grip should carry it")
        self.S["end"] = {"k": k, "E": (E + off).tolist(), "off_mm": (off / MM).tolist(), "rms_mm": fit[1] / MM}
        self.log(ph, "mouthpiece end measured", E=[round(v, 4) for v in E + off], off_mm=[round(v, 2) for v in off / MM])

    def controller(self):
        ph = "6 arm R fetches the controller"
        prog = self.S.setdefault("ctl_prog", {})
        u = T.u_of(AZ)
        if "pre" not in prog:
            k, r, bad = self.moves([{"arm": "R", "to": [0.5704, 0.6276, 1.33], "rot": rl(T.rot_R(AZ)), "joints": True}, {"arm": "R", "grip_mm": 50},
                                    {"arm": "R", "to": [0.6095, 0.6951, 1.15], "speed": 0.02}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "arm R could not get to the stand: " + bad.get("error", ""))
            prog["pre"] = k
            self.save()
        if "k" not in prog:
            k = prog["pre"]
            pts, who = self.points(ph, k, "R", ["controller_handle"])
            Hf = None if pts["controller_handle"] is None else self.handle_face(k, pts["controller_handle"])
            if Hf is None or abs(Hf[1] - self.handle_w) > 4 * MM:
                self.ask_teacher(ph, k, "R", ["controller_handle"], f"no handle-wide upright face at the controller_handle point ({None if Hf is None else round(Hf[1] / MM, 1)} mm)")
            face, w = Hf
            tool = np.array(self.arm(self.reply(k), "R")["tool_point"])
            ahead = float((face - tool) @ u)
            if not (0.010 < ahead < 0.06):
                self.ask_teacher(ph, k, "R", ["controller_handle"], f"the handle's face is {ahead / MM:.0f} mm ahead of the gripper, not 15-40")
            goal = np.array([face[0], face[1], 1.15]) + u * (0.018 - RAKE * (face[2] - 1.15))     # the back face leans: measured higher up, it is further out
            kk, r, bad = self.moves([{"arm": "R", "to": pl(goal), "speed": 0.005}, {"arm": "R", "grip_mm": 26}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "going onto the handle was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after closing on the handle")
            prog.update({"k": kk, "who": who, "width_mm": w / MM})
            self.save()
        if "out" not in prog:
            kk, r, bad = self.moves([{"arm": "R", "d": pl(-u * 0.04), "frame": "world", "speed": 0.004}, {"arm": "R", "to": [0.5604, 0.6103, 1.38], "speed": 0.02},
                                     {"arm": "R", "to": [0.30, 0.42, 1.385], "rot": rl(T.rot_R(-90.0)), "joints": True}, {"arm": "R", "to": [0.21, 0.42, 1.385], "speed": 0.01}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "bringing the controller over was stopped: " + bad.get("error", ""))
            self.held(r, ph, "with the controller over the bench")
            self.hold_ok(r, "L", ph, "while the controller came")
            prog["out"] = kk
            self.save()
        self.log(ph, "controller in arm R's jaws, nose near the pipette", handle_width_mm=round(prog["width_mm"], 1), who=prog["who"])

    def mate(self):
        ph = "7 measure the nose, line the pipette up with it, push the nose over the mouthpiece end"
        prog = self.S.setdefault("mate_prog", {})
        E0 = np.array(self.S["end"]["E"])

        def look_nose(k):
            tool = np.array(self.arm(self.reply(k), "R")["tool_point"])
            f = self.nose_fit(k, tool + RIM, 27.5)
            if f is None or f[2] > 0.3 * MM or np.linalg.norm(f[0] - (tool + RIM)) > 9 * MM:
                raise NeedTeacher("takeover", ph, f"arm L's depth does not show the nose's cone near where arm R's grip should put it ({None if f is None else (np.round((f[0] - tool - RIM) / MM, 1).tolist(), round(f[2] / MM, 2))})")
            return f[0], f[1], tool

        if "lean" not in prog:                                              # the controller sits a little differently in the jaws every time: measure it
            k0 = self.next_k() - 1
            O, n, tool = look_nose(k0)
            lean = float(np.degrees(np.arctan2(np.hypot(n[0], n[1]), -n[2])))
            d = 30.0 - lean                                                 # the pipette leans 30 degrees in arm L's level hold
            turned = 0.0
            if abs(d) > 1.0:
                tl = np.array(self.arm(self.reply(k0), "L")["tool_point"])
                h = float(np.degrees(np.arctan2(tl[1] - 0.42, tl[0] + 0.45)))
                k, r, bad = self.moves([{"arm": "L", "to": pl(tl), "rot": rl(tilted_rot("L", 90.0 + d, h)), "speed": 0.004}, {"wait": 0.5}])
                if bad is None:
                    turned = d
                elif abs(d) > 4.5:                                          # (the nose takes the pipette up to 5 degrees off its axis)
                    raise NeedTeacher("takeover", ph, f"the nose leans {lean:.1f} degrees and arm L could not turn the pipette to it: " + bad.get("error", ""))
            prog.update({"lean": lean, "turned": turned})
            self.save()
        lean_p = np.radians(30.0 - prog["turned"])
        a = np.array([np.sin(lean_p), 0.0, np.cos(lean_p)])                 # the pipette's axis now, tip to mouthpiece
        if "E" not in prog:
            k1 = self.next_k() - 1
            tl = np.array(self.arm(self.reply(k1), "L")["tool_point"])
            c, s_ = np.cos(np.radians(prog["turned"])), np.sin(np.radians(prog["turned"]))
            v = E0 - tl                                                     # (arm L turned about its tool point, in its own vertical plane)
            Ee = tl + np.array([c * v[0] - s_ * v[2], v[1], s_ * v[0] + c * v[2]])
            fit = self.rod_fit(k1, "L", Ee, -0.026, -0.002, self.r_mouth, 0.008, a=a)
            if fit is None or fit[1] > 1.0 * MM or np.linalg.norm(fit[0] - Ee) > 5 * MM:
                raise NeedTeacher("takeover", ph, f"arm L's depth does not show the mouthpiece end where the turned hold should put it ({None if fit is None else np.round((fit[0] - Ee) / MM, 1).tolist()})")
            O, n, tool = look_nose(k1)
            dy = float(O[1] - fit[0][1])                                    # sideways: arm L's to correct (arm R stays in its own plane)
            if abs(dy) > 0.0003:
                k, r, bad = self.moves([{"arm": "L", "d": [0, round(dy, 5), 0], "frame": "world", "speed": 0.004}, {"wait": 0.3}])
                if bad is not None:
                    raise NeedTeacher("takeover", ph, "arm L's sideways correction was stopped: " + bad.get("error", ""))
            E = fit[0] + np.array([0, dy, 0])
            ang = float(np.degrees(np.arccos(np.clip(-(n @ a), -1, 1))))
            prog.update({"E": E.tolist(), "O": O.tolist(), "n": n.tolist(), "R_tool": tool.tolist(), "dy": dy, "angle_deg": ang})
            self.save()
            if ang > 4.6:
                raise NeedTeacher("takeover", ph, f"the nose's axis and the pipette's still differ by {ang:.1f} degrees")
        E, O, n, tool = (np.array(prog[q]) for q in ("E", "O", "n", "R_tool"))
        nx = np.array([n[0], 0.0, n[2]]) / np.hypot(n[0], n[2])            # arm R moves in its own plane only
        if "k" not in prog:
            step = (E - nx * 0.005) - O                                     # the opening's middle to 5 mm above the mouthpiece end, on the nose's own axis
            goal = tool + np.array([step[0], 0.0, step[2]])
            if AX_R[0] - goal[0] - 0.020 * abs(nx[0]) < 0.215:
                raise NeedTeacher("takeover", ph, f"arm R would have to push from {np.round(goal, 4).tolist()}: too near its own axis")
            k, r, bad = self.moves([{"arm": "R", "to": pl(goal), "speed": 0.004}, {"wait": 0.5}, {"arm": "R", "d": pl(nx * 0.020), "frame": "world", "speed": 0.002}, {"wait": 0.5},
                                    {"arm": "R", "d": pl(-nx * 0.004), "frame": "world", "speed": 0.002}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "pushing the nose over the pipette was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after the push")
            self.hold_ok(r, "L", ph, "after the push")
            prog["k"] = k
            self.save()
        self.S["mate"] = {"k": prog["k"], "nose_lean_deg": prog["lean"], "pipette_turned_deg": prog["turned"], "sideways_mm": prog["dy"] / MM, "angle_left_deg": prog["angle_deg"]}
        self.log(ph, "nose pushed 15 mm over the mouthpiece end along its own axis, then 4 mm back", nose_lean_deg=round(prog["lean"], 2), pipette_turned_deg=round(prog["turned"], 2),
                 sideways_mm=round(prog["dy"] / MM, 2), angle_left_deg=round(prog["angle_deg"], 2))

    def nose_now(self, k):
        """The nose's opening and the axis pointing out of it, carried along with arm R since they were measured."""
        m = self.S["mate_prog"]
        return np.array(m["O"]) + np.array(self.arm(self.reply(k), "R")["tool_point"]) - np.array(m["R_tool"]), np.array(m["n"])

    def sleeve(self):
        ph = "8 sleeve off, down the pipette"
        prog = self.S.setdefault("sleeve_prog", {})
        n = np.array(self.S["mate_prog"]["n"])
        nx = np.array([n[0], 0.0, n[2]]) / np.hypot(n[0], n[2])
        if "k" not in prog:
            k, r, bad = self.moves([{"both": {"L": {"d": [0.02, 0, 0.03], "frame": "world"}, "R": {"d": [0.02, 0, 0.03], "frame": "world"}}, "speed": 0.004},
                                    {"arm": "L", "d": pl(nx * 0.285), "frame": "world", "speed": 0.01}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "pulling the sleeve off was stopped: " + bad.get("error", ""))
            self.held(r, ph, "after the sleeve pull")
            prog["k"] = k
            self.save()
        if "drop" not in prog:
            k, r, bad = self.moves([{"arm": "L", "to": [-0.059, 0.278, 1.1432], "rot": rl(tilted_rot("L", 90.0, -20.0)), "joints": True}, {"arm": "L", "grip_mm": 40}, {"wait": 1.5},
                                    lvL([-0.2, 0.42, 1.30]), {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "dropping the sleeve was stopped: " + bad.get("error", ""))
            prog["drop"] = k
            self.save()
        self.log(ph, "sleeve pulled 285 mm down the pipette and dropped")

    def verify(self):
        ph = "9 is the pipette hanging from the nose?"
        k = self.S["sleeve_prog"]["drop"]
        r = self.reply(k)
        self.held(r, ph, "at the end")
        rim, n = self.nose_now(k)
        up = -n
        fit = self.rod_fit(k, "L", rim, -0.25, -0.07, self.r_body, 0.010, a=up)   # a rod as thick as the bare pipette (the wrapped one is 14 mm), on the nose's axis
        if fit is None or fit[1] > 1.5 * MM or fit[2] < 150 or np.linalg.norm(fit[0] - rim) > 8 * MM:
            raise NeedTeacher("takeover", ph, f"arm L's depth does not show a bare pipette hanging from the nose ({None if fit is None else (np.round((fit[0] - rim) / MM, 1).tolist(), round(fit[1] / MM, 2), fit[2])})")
        off = fit[0] - rim
        wid = self.rod_width(k, "L", fit[0], -0.25, -0.07, a=up)
        if wid is None or wid[1] > 2 * self.r_body + 2.2 * MM:
            raise NeedTeacher("takeover", ph, f"the rod hanging from the nose measures {None if wid is None else round(wid[1] / MM, 1)} mm across: not a bare pipette")
        self.S["verdict"] = "done"
        self.S["result"] = {"readings": fit[2], "rms_mm": fit[1] / MM, "off_line_mm": (off / MM).tolist(), "across_mm": wid[1] / MM}
        self.log(ph, "bare pipette hangs from the nose: believed done", readings=fit[2], rms_mm=round(fit[1] / MM, 2), off_line_mm=[round(v, 1) for v in off / MM], across_mm=round(wid[1] / MM, 1))


if __name__ == "__main__":
    B.main(Attach)
