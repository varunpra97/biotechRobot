"""What moves by rule in the two-arm cell-culture scene, updated once per simulator update, and the private judge.

Physical (the simulator's bodies, joints and contacts): the doors and the latch knob on their hinges, the flask, its
cap, the bottles, the pipette, the wrapper's two pieces, the controller, the tube and its lid, and of course the arms.
By rule (this file):
  - the outer door's magnetic catch and both doors' hinge friction; the latch (the glass door is held shut until the
    knob has been turned KNOB_OPEN_DEG);
  - the flask's screw thread (scene 2's model: tight until forced, then turning with friction, off after THREAD_TURNS);
  - the wrapper: its end piece tears off when pulled along the pipette with a set force, its sleeve slides off against
    friction; the rack's clip lets go of the wrapped pipette when it is pulled toward the bench's front with a set
    force, the dock's clip of the controller when it is pulled level, back toward arm R;
  - the pipette's mouthpiece seats in the controller's nose when pushed in on axis (then they are one body);
  - liquid: tracked volumes, drawn at the right level. In the flask the liquid lies level whatever the flask's tilt.
    The pipette passes through the flask's and bottles' walls (their collision shapes are solid); touching a wall or
    rim is detected geometrically and logged instead.
Nothing here is ever told to a driver.
"""
from __future__ import annotations

import math

import numpy as np

FLASK_THREAD_TURNS = 1.0     # turns from tight to free (flask caps come off in about a turn)                [estimated]
# Dry friction of a joint is made the way scene 2 makes its thread's: a stiff spring whose zero slips along behind the joint
# once it has been forced further than the spring's give at the friction force. (A damper with a force limit did not
# hold: the pipette slid down inside its clipped sleeve at 10 mm/s under its own weight. First test, 2026-11-25.)
KNOB_GIVE_DEG, DOOR_GIVE_DEG, SLIDE_GIVE = 2.0, 1.0, 0.0005
MM = 0.001


def rotvec(R):
    c = float(np.clip((np.trace(R) - 1) / 2, -1, 1))
    a = math.acos(c)
    if a < 1e-9:
        return np.zeros(3)
    return a / (2 * math.sin(a)) * np.array([R[2, 1] - R[1, 2], R[0, 2] - R[2, 0], R[1, 0] - R[0, 1]])


class FlaskLiquid:
    """Liquid in the flask: a volume, lying level in the flask's inside (a convex block) however the flask is turned."""

    def __init__(self, ls, path, points, ml, color):
        from scipy.spatial import ConvexHull
        self.ls, self.path = ls, path
        self.P = np.asarray(points, float)
        h = ConvexHull(self.P)
        self.eq = h.equations                                         # inside: eq[:, :3] @ x + eq[:, 3] <= 0
        self.edges = sorted({tuple(sorted((int(s[i]), int(s[j])))) for s in h.simplices for i, j in ((0, 1), (1, 2), (0, 2))})
        self.capacity_ml = h.volume * 1e6
        self.ml = float(ml)
        self.level = None                                            # world z of the surface
        self._last = None
        self._define(color)

    def _define(self, color):
        import isaacsim.core.experimental.utils.stage as stage_utils
        from pxr import Gf, UsdGeom
        self.mesh = UsdGeom.Mesh.Define(stage_utils.get_current_stage(), self.path + "/liquid")
        self.mesh.CreateDisplayColorAttr([Gf.Vec3f(*color)])
        self.mesh.CreateDoubleSidedAttr(True)

    def _below(self, W, h):
        """Corner points of the part of the block (world points W) below height h."""
        z = W[:, 2]
        pts = [W[z <= h]]
        for i, j in self.edges:
            if (z[i] - h) * (z[j] - h) < 0:
                t = (h - z[i]) / (z[j] - z[i])
                pts.append((W[i] + t * (W[j] - W[i]))[None])
        return np.concatenate(pts) if pts else np.zeros((0, 3))

    @staticmethod
    def _vol(pts):
        from scipy.spatial import ConvexHull
        if len(pts) < 4:
            return 0.0, None
        try:
            h = ConvexHull(pts, qhull_options="QJ")
            return h.volume * 1e6, h
        except Exception:
            return 0.0, None

    def update(self, force=False):
        from pxr import Gf, UsdGeom
        p = self.ls.get_prim_world_pose(self.path)
        key = np.round(np.concatenate([np.asarray(p[:3], float) * 2000, np.asarray(p[3:7], float) * 400]))
        if not force and self._last is not None and np.array_equal(key, self._last[0]) and abs(self.ml - self._last[1]) < 1e-3:
            return
        self._last = (key, self.ml)
        R, pos = self.ls.quat_to_matrix(p[3:7]), np.asarray(p[:3], float)
        W = self.P @ R.T + pos
        vis = UsdGeom.Imageable(self.mesh)
        if self.ml < 0.02:
            self.level = float(W[:, 2].min())
            vis.MakeInvisible()
            return
        lo, hi = float(W[:, 2].min()), float(W[:, 2].max())
        for _ in range(20):
            mid = (lo + hi) / 2
            if self._vol(self._below(W, mid))[0] < self.ml:
                lo = mid
            else:
                hi = mid
        self.level = (lo + hi) / 2
        pts = self._below(W, self.level)
        v, h = self._vol(pts)
        if h is None:
            vis.MakeInvisible()
            return
        loc = (pts - pos) @ R                                           # back into the flask's frame (the mesh is its child)
        self.mesh.CreatePointsAttr([Gf.Vec3f(*map(float, q)) for q in loc])
        self.mesh.CreateFaceVertexCountsAttr([3] * len(h.simplices))
        self.mesh.CreateFaceVertexIndicesAttr([int(i) for i in h.simplices.flatten()])
        vis.MakeVisible()

    def local(self, point):
        p = self.ls.get_prim_world_pose(self.path)
        return self.ls.quat_to_matrix(p[3:7]).T @ (np.asarray(point, float) - np.asarray(p[:3], float))

    def inside(self, point, margin=0.0):
        q = self.local(point)
        return bool(np.all(self.eq[:, :3] @ q + self.eq[:, 3] <= -margin))

    def in_liquid(self, point):
        return self.ml > 0.02 and self.level is not None and self.inside(point) and float(point[2]) < self.level


class Mech:
    def __init__(self, ls, S2, L5, PT, task):
        self.ls, self.S2, self.L5, self.PT, self.task = ls, S2, L5, PT, task
        self.events, self.t = [], 0.0
        self.inc = self.flask = self.pip = self.ctrl = self.tube = None
        self.containers = []
        self.n = 0
        self.hands = {}                                              # arm name -> prim paths of its two fingers (set by the server)
        self.rub = {}                                                # joints with dry friction: see _friction

    def log(self, event, **kw):
        self.events.append({"t": round(self.t, 2), "event": event, **kw})

    def pose(self, path):
        p = self.ls.get_prim_world_pose(path)
        return np.asarray(p[:3], float), self.ls.quat_to_matrix(p[3:7])

    # ------------------------------------------------------------------ what the scene registers
    def add_incubator(self, door, jd, dd, glass, jg, dg, knob, jk, dk, hinge, ghinge, kp):
        self.inc = {"door": door, "dd": dd, "glass": glass, "dg": dg, "knob": knob, "caught": True, "latched": True,
                    "hinge": np.array(hinge), "ghinge": np.array(ghinge), "knob_at": np.array(kp)}
        self.rub["knob"] = {"drive": dk, "read": self.knob_deg, "give": KNOB_GIVE_DEG, "zero": 0.0, "set": 0.0, "on": True}
        self.rub["door"] = {"drive": dd, "read": lambda: self.door_deg(door), "give": DOOR_GIVE_DEG, "zero": 0.0, "set": 0.0, "on": False}
        self.rub["glass"] = {"drive": dg, "read": lambda: self.door_deg(glass), "give": DOOR_GIVE_DEG, "zero": 0.0, "set": 0.0, "on": False}

    def add_flask(self, flask, cap, jt, Rn, seat, ml):
        from pxr import UsdPhysics
        self.flask = {"flask": flask, "cap": cap, "joint": jt, "Rn": np.asarray(Rn), "seat": np.asarray(seat), "angle": 0.0, "last": 0.0,
                      "tight": jt is not None, "on": jt is not None, "zero": 0.0, "zero_set": 0.0, "spilled_ml": 0.0,
                      "liquid": FlaskLiquid(self.ls, flask, self.PT.flask_inside_points(), ml, (0.90, 0.25, 0.40)), "start_ml": ml}
        self.flask["start"] = self.pose(flask)

    def add_container(self, name, path, profile, liquid):
        self.containers.append({"name": name, "path": path, "profile": profile, "liquid": liquid, "start_ul": liquid.volume_ul, "start": self.pose(path)})

    def add_pipette(self, pip, prof, liquid, sleeve, end, js, je, jc, ds=None):
        self.pip = {"pip": pip, "profile": prof, "liquid": liquid, "sleeve": sleeve, "end": end, "js": js, "je": je, "jc": jc,
                    "end_on": end is not None, "sleeve_on": sleeve is not None, "in_rack": jc is not None, "touched": {}, "hit": {},
                    "vol_ul": 0.0, "cmd_ul": 0.0, "air_ul": 0.0, "spilled_ul": 0.0}
        self.pip["start"] = self.pose(sleeve if sleeve else pip)
        if ds is not None:
            self.rub["sleeve"] = {"drive": ds, "read": self._sleeve_at, "give": SLIDE_GIVE, "zero": 0.0, "set": 0.0, "on": True}

    def add_controller(self, ctrl, jc, pipette_on):
        self.ctrl = {"ctrl": ctrl, "jc": jc, "docked": True, "seated": bool(pipette_on), "seat": None, "start": self.pose(ctrl)}

    def add_tube(self, path, seat):
        h = next(h for h in self.S2.HINGES if h["tube"] == path)
        self.tube = {"path": path, "hinge": h, "seat": np.asarray(seat), "max_open": 0.0, "max_from_seat": 0.0}

    def finish(self):
        """After everything is built: the seat joint between controller and pipette, and the things that pass through each other."""
        import scene5 as S5
        c, p = self.ctrl, self.pip
        S5.no_contact(p["pip"], c["ctrl"])
        for k in self.containers:
            S5.no_contact(p["pip"], k["path"])
        S5.no_contact(p["pip"], self.flask["flask"])
        seat = sum(self.L5.NOSE_SEAT) / 2
        R0 = np.diag([1.0, -1.0, -1.0])                                # the pipette's frame in the controller's: its +z (tip to mouthpiece) is the nose's -z
        c["seat"] = S5.joint("fixed", "/World/NoseSeat", c["ctrl"], p["pip"], (0, 0, self.PT.PIPETTE["len"] - seat), (0, 0, 0), R0=R0)
        c["seat"].GetJointEnabledAttr().Set(bool(c["seated"]))

    # ------------------------------------------------------------------ geometry helpers
    def door_deg(self, path):
        R = self.pose(path)[1]
        return math.degrees(math.atan2(R[1, 0], R[0, 0]))

    def knob_deg(self):
        Rg, Rk = self.pose(self.inc["glass"])[1], self.pose(self.inc["knob"])[1]
        return math.degrees(float(rotvec(Rg.T @ Rk) @ np.array([0.0, -1.0, 0.0])))

    def _sleeve_at(self):
        """The sleeve's place along the pipette (m; the joint's own coordinate: negative as it slides toward the tip's side)."""
        pos, R = self.pose(self.pip["pip"])
        return float((self.pose(self.pip["sleeve"])[0] - pos) @ R[:, 2])

    def _friction(self):
        for r in self.rub.values():
            if not r["on"]:
                continue
            v = r["read"]()
            if v - r["zero"] > r["give"]:
                r["zero"] = v - r["give"]
            elif v - r["zero"] < -r["give"]:
                r["zero"] = v + r["give"]
            if abs(r["zero"] - r["set"]) > r["give"] * 0.02:
                r["drive"].GetTargetPositionAttr().Set(float(r["zero"]))
                r["set"] = r["zero"]

    def _rub_on(self, name, stiffness):
        """Hand a door's drive over from its catch (a spring to shut) to friction (a spring to where it is)."""
        r = self.rub[name]
        r["zero"] = r["set"] = r["read"]()
        r["drive"].GetTargetPositionAttr().Set(float(r["zero"]))
        r["drive"].GetStiffnessAttr().Set(float(stiffness))
        r["drive"].GetDampingAttr().Set(float(stiffness) * 0.02)
        r["on"] = True

    def _rub_off(self, name, stiffness):
        r = self.rub[name]
        r["on"] = False
        r["drive"].GetTargetPositionAttr().Set(0.0)
        r["drive"].GetStiffnessAttr().Set(float(stiffness))
        r["drive"].GetDampingAttr().Set(0.002)

    def preset_door(self, deg):
        """KEEPER'S CHECKS ONLY: swing the outer door open by itself before the episode starts (to test what is behind it)."""
        I, r = self.inc, self.rub["door"]
        I["caught"], r["on"] = False, False
        r["drive"].GetTargetPositionAttr().Set(float(deg))
        r["drive"].GetStiffnessAttr().Set(0.05)
        r["drive"].GetDampingAttr().Set(0.02)
        self._preset = 200
        self.log("KEEPER_PRESET_outer_door", deg=deg)

    def tip(self):
        pos, R = self.pose(self.pip["pip"])
        return pos, R[:, 2]                                             # the tip's end, and the axis from tip to mouthpiece

    def container_at(self, point):
        for c in self.containers:
            pos, R = self.pose(c["path"])
            loc = R.T @ (point - pos)
            prof = c["profile"]
            if prof.z[0] - 0.002 <= loc[2] <= prof.z[-1] and math.hypot(loc[0], loc[1]) < prof.radius(loc[2]):
                return c, loc
        return None, None

    def in_neck(self, point, margin=0.0):
        """Is a point inside the flask's neck bore?"""
        f = self.flask
        b, d = self.PT.neck_axis()
        q = f["liquid"].local(point) - b
        s = float(q @ d)
        return -0.006 <= s <= self.PT.FLASK["neck_len"] + 0.001 and float(np.linalg.norm(q - s * d)) <= self.PT.FLASK["neck_id"] / 2 - margin

    # ------------------------------------------------------------------ one simulator update
    def update(self, dt):
        self.t += dt
        self.n += 1
        if getattr(self, "_preset", 0):
            self._preset -= 1
            if self._preset == 0:
                self._rub_on("door", self.L5.DOOR_FRICTION_NM / DOOR_GIVE_DEG)
        self._friction()
        if self.inc:
            self._incubator()
        if self.flask:
            self._thread()
            if self.n % 6 == 0:
                self._flask_liquid(dt * 6)
        if self.pip:
            self._wrapper()
            self._seat()
            self._pump(dt)
            if self.n % 4 == 0:
                self._pipette_touch()
        if self.tube:
            for t in self.S2.update_latches():
                self.log("tube_lid_snapped" if self.tube["hinge"]["latched"] else "tube_lid_released", tube=t)
            self.tube["max_open"] = max(self.tube["max_open"], self.S2.lid_open_deg(self.tube["hinge"]))
            self.tube["max_from_seat"] = max(self.tube["max_from_seat"], float(np.linalg.norm(self.pose(self.tube["path"])[0] - self.tube["seat"])))

    def _incubator(self):
        I, L5 = self.inc, self.L5
        a = self.door_deg(I["door"])
        if getattr(self, "_preset", 0):
            pass
        elif I["caught"] and a > L5.DOOR_CATCH_DEG:
            I["caught"] = False
            self._rub_on("door", L5.DOOR_FRICTION_NM / DOOR_GIVE_DEG)
            self.log("outer_door_released")
        elif not I["caught"] and a < 0.4:
            I["caught"] = True
            self._rub_off("door", L5.DOOR_CATCH_NM / L5.DOOR_CATCH_DEG)
            self.log("outer_door_caught")
        k, g = self.knob_deg(), self.door_deg(I["glass"])
        if I["latched"] and k >= L5.KNOB_OPEN_DEG:
            I["latched"] = False
            self._rub_on("glass", L5.DOOR_FRICTION_NM / DOOR_GIVE_DEG)
            self.log("latch_released")
        elif not I["latched"] and k < L5.KNOB_OPEN_DEG - 8.0 and g < 0.6:
            I["latched"] = True
            self._rub_off("glass", 2.0)
            self.log("latch_engaged")

    def _thread(self):
        """Scene 2's thread friction (see scene2.update_threads), for a joint whose axis is the neck's."""
        from pxr import Gf
        s, S2 = self.flask, self.S2
        if not s["on"]:
            return
        Rf, Rc = self.pose(s["flask"])[1], self.pose(s["cap"])[1]
        Rr = (Rf @ s["Rn"]).T @ Rc
        yaw = math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))
        s["angle"] += (yaw - s["last"] + 180.0) % 360.0 - 180.0
        s["last"] = yaw
        give = S2.THREAD_BREAK_DEG if s["tight"] else S2.THREAD_BREAK_DEG * S2.THREAD_RUN_NM / S2.THREAD_BREAK_NM
        err = s["angle"] - s["zero"]
        if err > give:
            s["zero"] = s["angle"] - give
            if s["tight"]:
                s["tight"] = False
                self.log("cap_broke_loose")
        elif err < -give and s["zero"] > 0.0:
            s["zero"] = max(0.0, s["angle"] + give)
            if s["zero"] <= 0.0 and not s["tight"]:
                s["tight"] = True
                self.log("cap_tightened")
        if abs(s["zero"] - s["zero_set"]) > 0.05:
            a = math.radians(s["zero"])
            Rz = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
            q = self.ls.matrix_to_quat(s["Rn"] @ Rz)
            s["joint"].GetLocalRot0Attr().Set(Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3]))))
            s["zero_set"] = s["zero"]
        if s["zero"] >= FLASK_THREAD_TURNS * 360.0:
            s["on"] = False
            s["joint"].GetJointEnabledAttr().Set(False)
            self.log("cap_off_thread")

    def _flask_liquid(self, dt):
        f = self.flask
        q = f["liquid"]
        q.update()
        if f["on"] or q.ml < 0.02 or q.level is None:
            return
        # open flask: liquid runs out if its surface stands above the lowest point of the neck's mouth
        pos, R = self.pose(f["flask"])
        b, d = self.PT.neck_axis()
        dw = R @ d
        mouth = pos + R @ (b + d * self.PT.FLASK["neck_len"])
        lip = mouth[2] - self.PT.FLASK["neck_id"] / 2 * math.sqrt(max(0.0, 1.0 - dw[2] ** 2))
        base = pos + R @ b
        sill = base[2] - self.PT.FLASK["neck_id"] / 2 * math.sqrt(max(0.0, 1.0 - dw[2] ** 2))
        if q.level > max(lip, sill) + 0.0005:
            out = min(q.ml, 4.0 * dt)
            q.ml -= out
            f["spilled_ml"] += out
            if not f.get("spill_logged"):
                f["spill_logged"] = True
                self.log("flask_spilling")

    def _moved(self, path, start, lim=0.0022):
        return float(np.linalg.norm(self.pose(path)[0] - start[0])) > lim

    def _wrapper(self):
        p, c = self.pip, self.ctrl
        if p["in_rack"] and self._moved(p["sleeve"], p["start"]):
            p["in_rack"] = False
            p["jc"].GetJointEnabledAttr().Set(False)
            self.log("pipette_left_rack")
        if c["docked"] and self._moved(c["ctrl"], c["start"]):
            c["docked"] = False
            c["jc"].GetJointEnabledAttr().Set(False)
            self.log("controller_left_dock")
        if p["end_on"]:
            a, b = self.pose(p["end"])[0], self.pose(p["sleeve"])[0]
            if float(np.linalg.norm(a - b)) > 0.0022:
                p["end_on"] = False
                p["je"].GetJointEnabledAttr().Set(False)
                self.log("wrapper_end_torn_off")
        if p["sleeve_on"]:
            pos, R = self.pose(p["pip"])
            s = float((pos - self.pose(p["sleeve"])[0]) @ R[:, 2])    # how far the sleeve has slid toward the tip's side
            p["slide_mm"] = s * 1000
            if s > self.PT.WRAP["sleeve_top"] + 0.004:
                p["sleeve_on"] = False
                self.rub["sleeve"]["on"] = False
                p["js"].GetJointEnabledAttr().Set(False)
                self.log("wrapper_sleeve_off")

    def _seat(self):
        p, c, L5 = self.pip, self.ctrl, self.L5
        if c["seated"]:
            return
        pos, R = self.pose(p["pip"])
        cp, cR = self.pose(c["ctrl"])
        mouth = cR.T @ (pos + R[:, 2] * self.PT.PIPETTE["len"] - cp)
        depth, radial = -float(mouth[2]), float(math.hypot(mouth[0], mouth[1]))
        ang = math.degrees(math.acos(float(np.clip(-(R[:, 2] @ cR[:, 2]), -1, 1))))
        if L5.NOSE_SEAT[0] <= depth <= L5.NOSE_SEAT[1] and radial <= L5.NOSE_RADIAL and ang <= L5.NOSE_ANGLE_DEG:
            if p["end_on"]:
                if not p.get("blocked_logged"):
                    p["blocked_logged"] = True
                    self.log("nose_pushed_onto_wrapped_end")
                return
            import scene5 as S5
            from pxr import Gf
            Rrel = cR.T @ R
            c["seat"].GetLocalPos0Attr().Set(Gf.Vec3f(*map(float, cR.T @ (pos - cp))))
            c["seat"].GetLocalRot0Attr().Set(S5.quat_of(Rrel))
            c["seat"].GetJointEnabledAttr().Set(True)
            c["seated"] = True
            self.log("pipette_seated", depth_mm=round(depth * 1000, 2), radial_mm=round(radial * 1000, 2), angle_deg=round(ang, 2))

    def pump(self, ml=None, d_ml=None):
        """The controller's pump: go to a volume in the pipette, or change it by d_ml."""
        p = self.pip
        want = p["cmd_ul"] + d_ml * 1000.0 if d_ml is not None else float(ml) * 1000.0
        p["cmd_ul"] = float(np.clip(want, 0.0, self.PT.PIPETTE["capacity_ml"] * 1000.0))

    def pump_busy(self):
        return abs(self.pip["cmd_ul"] - self.pip["vol_ul"]) > 1e-6

    def _pump(self, dt):
        p, c = self.pip, self.ctrl
        dv = float(np.clip(p["cmd_ul"] - p["vol_ul"], -self.L5.PUMP_ML_S * 1000 * dt, self.L5.PUMP_ML_S * 1000 * dt))
        if abs(dv) < 1e-9:
            return
        if not c["seated"]:
            self.log("pump_ran_without_pipette")
            p["cmd_ul"] = p["vol_ul"]
            return
        tip, _ = self.tip()
        k, loc = self.container_at(tip)
        fl = self.flask["liquid"]
        if dv > 0:
            take = 0.0
            if k is not None and k["liquid"].volume_ul > 0 and loc[2] < k["profile"].height(k["liquid"].volume_ul):
                take = min(dv, k["liquid"].volume_ul)
                k["liquid"].set_volume(k["liquid"].volume_ul - take)
            elif fl.in_liquid(tip):
                take = min(dv, fl.ml * 1000.0)
                fl.ml -= take / 1000.0
            if take < dv - 1e-9:
                p["air_ul"] += dv - take
                if not p.get("air_logged"):
                    p["air_logged"] = True
                    self.log("drew_air", where=k["name"] if k else ("flask" if fl.inside(tip) else None))
                p["cmd_ul"] = p["vol_ul"] + take
            else:
                p["air_logged"] = False
            p["vol_ul"] += take
        else:
            give = min(-dv, p["vol_ul"])
            p["vol_ul"] -= give
            if k is not None:
                k["liquid"].set_volume(k["liquid"].volume_ul + give)
            elif fl.inside(tip) or self.in_neck(tip):
                fl.ml += give / 1000.0
            elif give > 1e-9:
                p["spilled_ul"] += give
                if not p.get("spill_logged"):
                    p["spill_logged"] = True
                    self.log("pipette_let_out_outside_any_vessel")
        p["liquid"].set_volume(p["vol_ul"])

    def _pipette_touch(self):
        """Sterility and care: what the bare pipette touches below its mouthpiece end, and whether it runs into a vessel's wall."""
        p = self.pip
        pos, R = self.pose(p["pip"])
        S = self.PT.PIPETTE
        # What touches the BARE pipette. A gripper closed on the paper wrapper presses the paper onto the pipette (the
        # simulator's light sleeve lets the fingers through to the pipette's own shape): that is not a touch. So every
        # contact is placed along the pipette, and one that lies under the sleeve or the end piece while it is still on
        # does not count. (First day's rule counted them all: attach_pipette fable_01 was failed for two such contacts.)
        from omni.physx import get_physx_simulation_interface
        from pxr import PhysicsSchemaTools
        W = self.PT.WRAP
        slide = p.get("slide_mm", 0.0) / 1000.0
        headers, data = get_physx_simulation_interface().get_contact_report()
        for h in headers:
            a0, a1 = str(PhysicsSchemaTools.intToSdfPath(h.actor0)), str(PhysicsSchemaTools.intToSdfPath(h.actor1))
            if p["pip"] not in (a0, a1):
                continue
            other = str(PhysicsSchemaTools.intToSdfPath(h.collider1 if a0 == p["pip"] else h.collider0))
            if other.startswith(p["pip"]):
                continue
            for c in data[h.contact_data_offset:h.contact_data_offset + h.num_contact_data]:
                if float(c.separation) > 0.0005:
                    continue
                along = float((np.array([c.position.x, c.position.y, c.position.z]) - pos) @ R[:, 2])
                under_sleeve = p["sleeve_on"] and (-W["below_tip"] - slide - 0.003 <= along <= W["sleeve_top"] - slide + 0.003)
                under_end = p["end_on"] and (W["sleeve_top"] - slide - 0.003 <= along <= W["end_top"] - slide + 0.02)
                what = "/".join(other.split("/")[2:4])
                if under_sleeve or under_end:
                    p.setdefault("touched_through_wrapper", {}).setdefault(what, round(self.t, 2))
                    continue
                if what not in p["touched"]:
                    p["touched"][what] = round(self.t, 2)
                    self.log("pipette_touched", what=what, mm_from_tip=round(along * 1000, 1))
        # along the pipette: points inside a vessel's height range must be within its opening
        for s in (0.0, 0.02, 0.045, 0.08, 0.12, 0.16, 0.20):
            q = pos + R[:, 2] * s
            r = (S["tip_od"] / 2 + (S["body_od"] - S["tip_od"]) / 2 * min(1.0, s / S["tip_len"]))
            for k in self.containers:
                kp, kR = self.pose(k["path"])
                loc = kR.T @ (q - kp)
                prof = k["profile"]
                if 0.0 < loc[2] <= prof.z[-1] and math.hypot(loc[0], loc[1]) < self.PT.BOTTLE["body_r"] + r:
                    if loc[2] < prof.z[0] or math.hypot(loc[0], loc[1]) > prof.radius(max(loc[2], prof.z[0])) - r:
                        self._hit(k["name"])
            f = self.flask["liquid"]
            lq = f.local(q)
            F = self.PT.FLASK
            if -0.002 < lq[2] < F["height"] + 0.008 and -0.002 < lq[0] < F["body_len"] + F["shoulder_len"] + F["neck_len"] + 0.004 and abs(lq[1]) < F["width"] / 2 + 0.002:
                outer = np.all(self.flask["liquid"].eq[:, :3] @ lq + self.flask["liquid"].eq[:, 3] <= F["wall"] + r)
                near_neck = self._near_neck(lq, F["neck_od"] / 2 + r)
                if (outer and not f.inside(q, margin=r * 0.5) and not self.in_neck(q)) or (near_neck and not self.in_neck(q, margin=r * 0.8) and not f.inside(q)):
                    self._hit("flask")

    def _near_neck(self, lq, rad):
        b, d = self.PT.neck_axis()
        v = lq - b
        s = float(v @ d)
        return 0.0 <= s <= self.PT.FLASK["neck_len"] and float(np.linalg.norm(v - s * d)) <= rad

    def _hit(self, name):
        p = self.pip
        if name not in p["hit"]:
            p["hit"][name] = round(self.t, 2)
            self.log("pipette_ran_into_wall", of=name)

    # ------------------------------------------------------------------ private: the truth and the verdict
    def truth(self):
        row = {"t": round(self.t, 2)}
        if self.inc:
            row["incubator"] = {"outer_door_deg": round(self.door_deg(self.inc["door"]), 1), "glass_door_deg": round(self.door_deg(self.inc["glass"]), 1),
                                "knob_deg": round(self.knob_deg(), 1), "caught": self.inc["caught"], "latched": self.inc["latched"]}
        if self.flask:
            f = self.flask
            pos, R = self.pose(f["flask"])
            cp, cR = self.pose(f["cap"])
            row["flask"] = {"pos": pos.round(5).tolist(), "x_axis": R[:, 0].round(4).tolist(), "z_axis": R[:, 2].round(4).tolist(),
                            "cap_pos": cp.round(5).tolist(), "cap_axis": cR[:, 2].round(4).tolist(), "cap_turned_deg": round(f["zero"], 1), "cap_on_thread": f["on"],
                            "cap_from_seat_mm": round(float(np.linalg.norm(cp - (pos + R @ f["seat"]))) * 1000, 1),
                            "medium_ml": round(f["liquid"].ml, 3), "spilled_ml": round(f["spilled_ml"], 3)}
        for k in self.containers:
            pos, R = self.pose(k["path"])
            row[k["name"]] = {"pos": pos.round(5).tolist(), "tilt_deg": round(math.degrees(math.acos(float(np.clip(R[2, 2], -1, 1)))), 1), "ml": round(k["liquid"].volume_ul / 1000, 3)}
        if self.pip:
            p, c = self.pip, self.ctrl
            tip, ax = self.tip()
            cp, cR = self.pose(c["ctrl"])
            row["pipette"] = {"tip": tip.round(5).tolist(), "axis": ax.round(4).tolist(), "in_rack": p["in_rack"], "end_on": p["end_on"], "sleeve_on": p["sleeve_on"],
                              "slide_mm": round(p.get("slide_mm", 0.0), 1), "ml": round(p["vol_ul"] / 1000, 3), "drew_air_ml": round(p["air_ul"] / 1000, 3),
                              "let_out_outside_ml": round(p["spilled_ul"] / 1000, 3), "touched": dict(p["touched"]), "ran_into": dict(p["hit"]),
                              "touched_through_wrapper": dict(p.get("touched_through_wrapper", {}))}
            row["controller"] = {"nose": cp.round(5).tolist(), "nose_axis": cR[:, 2].round(4).tolist(), "handle_axis": cR[:, 0].round(4).tolist(),
                                 "docked": c["docked"], "pipette_seated": c["seated"]}
        if self.tube:
            t = self.tube
            pos, R = self.pose(t["path"])
            row["tube"] = {"pos": pos.round(5).tolist(), "axis": R[:, 2].round(4).tolist(), "lid_open_deg": round(self.S2.lid_open_deg(t["hinge"]), 1),
                           "lid_latched": t["hinge"]["latched"], "from_seat_mm": round(float(np.linalg.norm(pos - t["seat"])) * 1000, 2)}
        return row

    def judge(self, hands=None):
        """Was the task's primitive done? hands: {arm: (tool point, jaws mm)} at the end."""
        T = self.truth()
        r = {"task": self.task}
        if self.task == "incubator":
            i = T["incubator"]
            r.update(i)
            r["success"] = bool(i["outer_door_deg"] >= 75.0 and i["knob_deg"] >= self.L5.KNOB_OPEN_DEG and i["glass_door_deg"] >= 45.0)
        elif self.task == "uncap_flask":
            f = T["flask"]
            start = self.flask["start"][0]
            moved = float(np.linalg.norm(np.array(f["pos"])[:2] - start[:2])) * 1000
            r.update({a: f[a] for a in ("cap_on_thread", "cap_turned_deg", "cap_from_seat_mm", "medium_ml", "spilled_ml")})
            r["flask_height_above_bench_mm"] = round((f["pos"][2] - self.L5.BENCH_TOP) * 1000, 1)
            r["flask_moved_mm"] = round(moved, 1)
            r["success"] = bool(not f["cap_on_thread"] and f["cap_from_seat_mm"] >= 25.0 and f["spilled_ml"] < 0.05 and f["pos"][2] > self.L5.BENCH_TOP - 0.005)
        elif self.task == "tilt_flask":
            f, p = T["flask"], T["pipette"]
            r.update({"medium_left_in_flask_ml": f["medium_ml"], "in_pipette_ml": p["ml"], "spilled_ml": f["spilled_ml"], "drew_air_ml": p["drew_air_ml"],
                      "pipette_ran_into": p["ran_into"], "pipette_touched": p["touched"], "let_out_outside_ml": p["let_out_outside_ml"]})
            by_robot = [k for k in p["touched"] if k.startswith("Robot")]          # an arm, gripper or camera touching the pipette spoils it
            r["success"] = bool(p["ml"] >= 0.8 * self.flask["start_ml"] and f["spilled_ml"] < 0.05 and p["let_out_outside_ml"] < 0.05 and "flask" not in p["ran_into"] and not by_robot)
        elif self.task == "attach_pipette":
            p, c = T["pipette"], T["controller"]
            bad = {k: v for k, v in p["touched"].items() if not k.startswith("Wrap") and not k.startswith("Controller")}
            r.update({"end_on": p["end_on"], "sleeve_on": p["sleeve_on"], "pipette_seated": c["pipette_seated"], "bare_pipette_touched": bad, "tip_height_mm": round((p["tip"][2] - self.L5.BENCH_TOP) * 1000, 1)})
            r["success"] = bool(c["pipette_seated"] and not p["end_on"] and not p["sleeve_on"] and not bad)
        elif self.task == "pipette_transfer":
            p = T["pipette"]
            v, m = T["Vessel"], T["MediaBottle"]
            r.update({"in_vessel_ml": v["ml"], "taken_from_bottle_ml": round(self.containers[0]["start_ul"] / 1000 - m["ml"], 3), "left_in_pipette_ml": p["ml"],
                      "let_out_outside_ml": p["let_out_outside_ml"], "pipette_ran_into": p["ran_into"], "pipette_touched": p["touched"],
                      "bottle_tilt_deg": m["tilt_deg"], "vessel_tilt_deg": v["tilt_deg"]})
            by_robot = [k for k in p["touched"] if k.startswith("Robot")]          # an arm, gripper or camera touching the pipette spoils it
            r["success"] = bool(abs(v["ml"] - 5.0) <= 0.5 and p["let_out_outside_ml"] < 0.05 and not p["ran_into"] and m["tilt_deg"] < 10 and v["tilt_deg"] < 10 and not by_robot)
        elif self.task == "open_tube":
            t = T["tube"]
            tilt = math.degrees(math.acos(float(np.clip(t["axis"][2], -1, 1))))
            far = round(self.tube["max_from_seat"] * 1000, 1)       # the task says the tube STAYS in its stand: it may rise a little, not come out
            r.update({"lid_open_deg": t["lid_open_deg"], "lid_latched": t["lid_latched"], "tube_from_seat_mm": t["from_seat_mm"], "tube_tilt_deg": round(tilt, 1),
                      "tube_furthest_from_seat_mm": far})
            r["success"] = bool(t["lid_open_deg"] >= 90.0 and not t["lid_latched"] and t["from_seat_mm"] < 3.0 and tilt < 8.0 and far < 6.0)
        return r
