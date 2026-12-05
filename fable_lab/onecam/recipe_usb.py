"""The USB recipe for the one-camera robot: data/onecam/usb/skills.md (what Fable's drivers arrived at with the wrist
colour + depth camera) written as a program. The small model says where the socket opening, the plug's grip and the
plug's tip are in a picture; everything else is measurement, moves and checks. See recipe_base.py.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/recipe_usb.py <episode name> [--seed N] [--force]

Sizes come from task.json (known_dimensions_mm). Three figures come from the drivers' notes, not from task.json: the
plug's centre line sits 2.0 mm below the tool point after a grasp at desk + 6 mm; the lead-in lips stand about 1.4 mm
in front of the block's face; the back wall gives way above about 20 N, so the last millimetre is felt in small steps.
"""
from __future__ import annotations

import numpy as np

import geom
import recipe_base
from ctl import rot_down, rot_list
from recipe_base import MM, NeedTeacher


class Usb(recipe_base.Run):
    TASK = "usb"
    PHASES = ["first_look", "socket", "plug", "grasp", "line_up", "insert", "release"]

    def __init__(self, D):
        super().__init__(D)
        d = self.ep.task["known_dimensions_mm"]
        self.grip_L, self.grip_W, self.grip_H = d["plug_moulded_grip"]["length"], d["plug_moulded_grip"]["width"], d["plug_moulded_grip"]["thickness"]
        self.shell_L, self.shell_W, self.shell_H = d["plug_metal_shell"]["length"], d["plug_metal_shell"]["width"], d["plug_metal_shell"]["thickness"]
        self.open_W, self.open_depth = d["socket_opening"]["width"], d["socket_opening"]["depth"]
        self.open_h = d["socket_block"]["opening_centre_above_desk"]
        self.block_h = d["socket_block"]["height"]
        self.tip_from_tool = self.grip_L / 2 + self.shell_L            # tool point (grip's middle) to the shell's tip

    # ------------------------------------------------------------------ measurements with their checks
    def grip_on_desk(self, k, pts, close):
        """The plug's grip from the depth picture: the level patch at the grip's top height round the pointed place, and the
        rectangle that holds it. Checked against the grip's stated length and width. Returns (dict or None, why)."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        if pts.get("plug_grip") is None:
            return None, "no plug_grip point"
        P = geom.point_at(c, d, *pts["plug_grip"])
        top = self.desk + self.grip_H * MM
        if P is None:
            return None, "no depth reading at the plug_grip point"
        if abs(P[2] - top) > 2.5 * MM:
            return None, f"the plug_grip point is {(P[2] - self.desk) / MM:.1f} mm above the desk, not on a {self.grip_H:.0f} mm high grip"
        r = geom.level_patch(c, d, pts["plug_grip"], top - (0.55 if close else 0.7) * MM, top + 1.6 * MM)   # (the strain relief's top is only 1 mm lower)
        if r is None or len(r[0]) < 300:
            return None, "no level patch at the grip's height at the point"
        ctr, ax, a, b = geom.box_top(r[0])
        tol = (1.3, 1.1) if close else (5.5, 3.0)                       # from far off the shell's top (1.75 mm lower) leaks into the patch
        if abs(a / MM - self.grip_L) > tol[0] or abs(b / MM - self.grip_W) > tol[1]:
            return None, f"the patch at the point is {a / MM:.1f} x {b / MM:.1f} mm, not a {self.grip_L:.0f} x {self.grip_W:.0f} mm grip"
        if pts.get("plug_shell_tip") is None:
            return None, "no plug_shell_tip point"
        T = geom.point_at(c, d, *pts["plug_shell_tip"])
        if T is None:
            T = c.on_plane_z(*pts["plug_shell_tip"], self.desk + (self.grip_H + self.shell_H) / 2 * MM)
        along = float((T[:2] - ctr) @ ax) / MM
        if not (self.grip_L / 2 + 2 < abs(along) < self.tip_from_tool + 6) or abs(float((T[:2] - ctr) @ np.array([-ax[1], ax[0]]))) > 5 * MM:
            return None, f"the plug_shell_tip point is {along:.1f} mm along the grip from its middle: not at the end of a shell"
        tip = ax * np.sign(along)
        return {"centre": ctr.tolist(), "tip_dir": tip.tolist(), "dims_mm": [a / MM, b / MM], "points": int(len(r[0]))}, None

    def face(self, k, pts, max_scatter_mm, rough=False):
        """The block's upright face round the opening, from the depth picture: its outward normal (toward the camera) and a
        point on it at the opening's height. Returns (dict or None, why)."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        if pts.get("socket_opening") is None:
            return None, "no socket_opening point"
        P = geom.point_at(c, d, *pts["socket_opening"], r=8, rim=True)
        if P is None:
            return None, "no depth reading round the socket_opening point"
        if abs(P[2] - (self.desk + self.open_h * MM)) > 7 * MM:
            return None, f"the socket_opening point is {(P[2] - self.desk) / MM:.1f} mm above the desk, not near {self.open_h:.0f} mm"
        X, _ = geom.cloud_near(c, d, pts["socket_opening"][0], pts["socket_opening"][1], 130)
        sel = (X[:, 2] > self.desk + 4 * MM) & (X[:, 2] < self.desk + (self.block_h - 4) * MM) & (np.linalg.norm(X[:, :2] - P[:2], axis=1) < 22 * MM)
        if sel.sum() < 400:
            return None, "too few depth readings on an upright face round the point"
        n, off, s, keep = geom.upright_plane(X[sel])
        share = 0.6                                                     # of the readings round the point that must lie on the plane
        if rough and (s / MM > max_scatter_mm or keep.sum() < 0.6 * sel.sum()):
            # From far off a second face of the block can be among the readings (rc_203: seen nearly edge-on). For the first,
            # rough look take the upright plane that holds the most readings and passes the pointed place.
            got = geom.main_upright_plane(X[sel], P[:2], near=3.5 * MM)
            if got is not None and got[3].sum() >= 0.4 * sel.sum():
                n, off, s, keep = got
                share = 0.4
        if n @ (c.p[:2] - P[:2]) < 0:
            n, off = -n, -off
        if s / MM > max_scatter_mm or keep.sum() < share * sel.sum():
            return None, f"the readings round the point do not lie on one upright plane (scatter {s / MM:.2f} mm)"
        q = P[:2] + n * (off - P[:2] @ n)                                # the pointed place, put onto the plane
        return {"normal": n.tolist(), "offset": off, "on_face": [float(q[0]), float(q[1]), self.desk + self.open_h * MM], "scatter_mm": s / MM, "points": int(keep.sum())}, None

    def opening_along_face(self, k, F):
        """The opening's middle along the face from the colour picture: the outer ends of the two bright lips, on lines laid
        on the face at several heights. Returns (offset in mm along e from F['on_face'], lip-to-lip width, heights used)."""
        c, g = self.ep.cam(k), self.gray(k)
        n = np.array([*F["normal"], 0.0])
        e = np.cross([0, 0, 1.0], n)
        s = np.arange(-14, 14.001, 0.02)
        rows = []
        for dz in np.arange(-2.0, 2.01, 0.5):                           # lines at several heights; those that cross both lips count
            P0 = np.array(F["on_face"]) + n * 1.4 * MM + np.array([0, 0, dz * MM])
            prof = geom.sample_line(g, c, P0, e, s)
            o = geom.opening_ends(s, prof, half_mm=self.open_W / 2)
            if o and o.get("centre") is not None:                      # the first guess may be a millimetre or two off: centre and go again
                o2 = geom.opening_ends(s - o["centre"], prof, half_mm=self.open_W / 2)
                if o2 and o2.get("centre") is not None and o2["dark_left"] is not None and o2["dark_right"] is not None and 13.6 < o2["width"] < 15.8:
                    rows.append((o["centre"] + o2["centre"], o2["width"]))
        if len(rows) < 3:
            return None
        R = np.array(rows)
        return float(np.median(R[:, 0])), float(np.median(R[:, 1])), len(rows), float(np.percentile(R[:, 0], 85) - np.percentile(R[:, 0], 15))

    def held_shell(self, k):
        """The held plug's shell in the tool's frame, from the depth picture: the level patch just above the tool point's height
        ahead of the grip. Returns dict(y_mid_mm, width_mm, top_above_tool_mm) or None."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        st = self.ep.reply(k)["state"]["arm"]
        tp, R = np.array(st["tool_point"]), np.array(st["tool_axes_columns"])
        X0 = tp + R @ np.array([(self.grip_L / 2 + self.shell_L / 2) * MM, 0, -0.3 * MM])
        r = geom.level_patch(c, d, c.project(X0)[0], tp[2] - 0.8 * MM, tp[2] + 1.4 * MM, half_px=130)
        if r is None:
            return None
        L = (r[0] - tp) @ R / MM
        mids, widths = [], []
        for x0 in np.arange(self.grip_L / 2 + 2.0, self.tip_from_tool - 1.0, 1.0):
            m = np.abs(L[:, 0] - x0) < 0.6
            if m.sum() > 15:
                lo, hi = np.percentile(L[m, 1], 1), np.percentile(L[m, 1], 99)
                mids.append((lo + hi) / 2), widths.append(hi - lo)
        if len(mids) < 4:
            return None
        return {"y_mid_mm": float(np.median(mids)), "width_mm": float(np.median(widths)), "top_above_tool_mm": float(np.median(-L[:, 2])), "stations": len(mids)}

    def opening_floor(self, k, So):
        """The opening's middle along the face from the depth picture taken with the plug in front of it: readings on the
        opening's floor run from wall to wall. Returns (offset mm along e from the socket's measured middle, span mm) or None."""
        c, d = self.ep.cam(k), self.ep.depth(k)
        n = np.array([*So["normal"], 0.0])
        e = np.cross([0, 0, 1.0], n)
        op = np.array(So["opening"])
        X, _ = geom.cloud_near(c, d, *c.project(op - n * 3 * MM)[0], 70)
        floor = self.desk + (self.open_h - 2.56) * MM
        m = (np.abs(X[:, 2] - floor) < 0.7 * MM) & ((X - op) @ n < -1.0 * MM) & ((X - op) @ n > -(self.open_depth - 0.5) * MM) & (np.abs((X - op) @ e) < 9 * MM)
        if m.sum() < 60:
            return None
        t = (X[m] - op) @ e / MM
        lo, hi = np.percentile(t, 1), np.percentile(t, 99)
        return float((lo + hi) / 2), float(hi - lo)

    # ------------------------------------------------------------------ phases
    def first_look(self):
        ph = "1 first look"
        k, r = self.ep.look()
        names = ["socket_opening", "plug_grip", "plug_shell_tip"]
        pts, who = self.points(ph, k, names)
        G, why = self.grip_on_desk(k, pts, close=False)
        if G is None:
            self.ask_teacher(ph, k, names, "plug: " + why)
        F, why = self.face(k, pts, max_scatter_mm=1.6, rough=True)
        if F is None:
            self.ask_teacher(ph, k, names, "socket: " + why)
        self.S["rough"] = {"k": k, "grip": G, "face": F}
        self.log(ph, "found the plug and the socket's face", who=who, grip_patch_mm=[round(v, 1) for v in G["dims_mm"]], face_scatter_mm=round(F["scatter_mm"], 2))

    def socket(self):
        ph = "2 measure the socket"
        F0 = self.S["rough"]["face"]
        n = np.array(F0["normal"])
        q = np.array(F0["on_face"])
        prog = self.S.setdefault("socket_view", {})
        if "k" not in prog:
            p = q[:2] - n * 14 * MM
            k, r, bad = self.moves([{"to": [round(float(p[0]), 4), round(float(p[1]), 4), round(q[2] + 0.030, 4)], "rot": rot_list(rot_down(-n)), "joints": True}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "cannot reach the view of the socket's face: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        pts, who = self.points(ph, k, ["socket_opening"])
        c = self.ep.cam(k)
        if pts["socket_opening"] is None or np.linalg.norm(c.project(q)[0] - np.array(pts["socket_opening"])) > 60:
            self.ask_teacher(ph, k, ["socket_opening"], "the socket_opening point is not where the first look put the opening")
        F, why = self.face(k, pts, max_scatter_mm=0.4)
        if F is None:
            self.ask_teacher(ph, k, ["socket_opening"], "socket: " + why)
        # The opening's middle along the face. The drivers found the two bright lips are not symmetric (their midpoint was up
        # to 0.3 mm off) and took the middle from depth readings on the opening's FLOOR, which run from wall to wall. Both are
        # measured here; the floor's is used, and the two must not disagree grossly.
        o = self.opening_along_face(k, F)
        fl = self.opening_floor(k, {"normal": F["normal"], "opening": F["on_face"]})
        if fl is None or abs(fl[1] - self.open_W) > 0.7:
            raise NeedTeacher("takeover", ph, f"the opening's floor could not be measured from wall to wall by depth (got {fl})")
        if o is not None and abs(o[0] - fl[0]) > 0.45:
            raise NeedTeacher("takeover", ph, f"the opening's middle by its floor ({fl[0]:.2f} mm) and by its lips ({o[0]:.2f} mm) disagree")
        n = np.array([*F["normal"], 0.0])
        e = np.cross([0, 0, 1.0], n)
        opening = np.array(F["on_face"]) + e * fl[0] * MM
        o = o or (None, None, 0, None)
        self.S["socket"] = {"k": k, "normal": F["normal"], "opening": [float(v) for v in opening], "turn_deg": float(np.degrees(np.arctan2(n[1], n[0]))), "face_scatter_mm": F["scatter_mm"],
                            "floor_span_mm": fl[1], "lips_middle_minus_floor_middle_mm": (None if o[0] is None else o[0] - fl[0]), "lips_width_mm": o[1], "who": who}
        self.log(ph, "socket measured", **{a: (round(b, 3) if isinstance(b, float) else b) for a, b in self.S["socket"].items() if a not in ("opening", "normal")})

    def plug(self):
        ph = "3 measure the plug"
        G0 = self.S["rough"]["grip"]
        ctr, tip = np.array(G0["centre"]), np.array(G0["tip_dir"])
        prog = self.S.setdefault("plug_view", {})
        if "k" not in prog:
            p = ctr + tip * 36 * MM
            R = rot_list(rot_down(tip))
            k, r, bad = self.moves([{"d": [0, 0, 0.045], "frame": "world", "speed": 0.05},
                                    {"to": [round(float(p[0]), 4), round(float(p[1]), 4), round(self.desk + 0.090, 4)], "rot": R, "joints": True},
                                    {"to": [round(float(p[0]), 4), round(float(p[1]), 4), round(self.desk + 0.024, 4)], "speed": 0.03}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "cannot reach the view over the plug: " + bad.get("error", ""))
            prog["k"] = k
            self.save()
        k = prog["k"]
        names = ["plug_grip", "plug_shell_tip"]
        pts, who = self.points(ph, k, names)
        G, why = self.grip_on_desk(k, pts, close=True)
        if G is None:
            self.ask_teacher(ph, k, names, "plug: " + why)
        moved = float(np.linalg.norm(np.array(G["centre"]) - ctr)) / MM
        turn = float(np.degrees(np.arccos(np.clip(np.array(G["tip_dir"]) @ tip, -1, 1))))
        if moved > 4.0 or turn > 8.0:
            raise NeedTeacher("takeover", ph, f"the close view puts the plug {moved:.1f} mm and {turn:.1f} deg from where the first look put it")
        self.S["plug"] = {"k": k, "centre": G["centre"], "tip_dir": G["tip_dir"], "dims_mm": G["dims_mm"], "from_first_look_mm": moved, "from_first_look_deg": turn, "who": who}
        self.log(ph, "plug measured", dims_mm=[round(v, 2) for v in G["dims_mm"]], from_first_look_mm=round(moved, 2), from_first_look_deg=round(turn, 2))

    def grasp(self):
        ph = "4 pick the plug up"
        P = self.S["plug"]
        c, tip = np.array(P["centre"]), np.array(P["tip_dir"])
        xy = [round(float(c[0]), 4), round(float(c[1]), 4)]
        k, r, bad = self.moves([{"to": [*xy, round(self.desk + 0.035, 4)], "rot": rot_list(rot_down(tip)), "speed": 0.03}, {"grip_mm": 40},
                                {"to": [*xy, round(self.desk + 0.006, 4)], "speed": 0.008, "max_push_N": 6},
                                {"grip_mm": self.grip_W - 1.0}, {"wait": 0.5}])
        g = r["state"]["gripper"]
        if bad is not None or not (self.grip_W - 1.1 < g["between_jaw_faces_mm"] < self.grip_W + 0.2) or g["finger_push_N"][0] < 15:
            raise NeedTeacher("takeover", ph, f"the grip does not feel right (jaws {g['between_jaw_faces_mm']} mm apart, push {g['finger_push_N'][0]} N, {bad.get('error', '') if bad else 'moves ok'})")
        k, r, bad = self.moves([{"d": [0, 0, 0.020], "frame": "world", "speed": 0.01}, {"wait": 0.4}])
        g = r["state"]["gripper"]
        if bad is not None or g["finger_push_N"][0] < 15:
            raise NeedTeacher("takeover", ph, "the plug was lost on the lift")
        self.S["grasp"] = {"k": k, "jaws_mm": g["between_jaw_faces_mm"], "finger_push_N": g["finger_push_N"][0]}
        self.log(ph, "plug held", **self.S["grasp"])

    def line_up(self):
        ph = "5 line up with the socket"
        So = self.S["socket"]
        n = np.array(So["normal"])
        op = np.array(So["opening"][:2])
        R = rot_down(-n)
        tp = op + n * (20.0 + self.tip_from_tool) * MM
        z = self.desk + (self.open_h + 2.0) * MM                       # the plug's centre line is 2.0 mm below the tool point
        k, r, bad = self.moves([{"to": [round(float(tp[0]), 5), round(float(tp[1]), 5), round(z + 0.009, 4)], "rot": rot_list(R), "speed": 0.02},
                                {"to": [round(float(tp[0]), 5), round(float(tp[1]), 5), round(z, 5)], "speed": 0.01, "max_push_N": 5}, {"wait": 0.5}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "could not get in front of the socket: " + bad.get("error", ""))
        tries = []
        for i in range(3):
            m = self.held_shell(k)
            if m is None or abs(m["width_mm"] - self.shell_W) > 0.8:
                raise NeedTeacher("takeover", ph, f"cannot measure the shell in the jaws ({m})")
            if abs(m["top_above_tool_mm"] - 0.3) > 0.7:
                raise NeedTeacher("takeover", ph, f"the held shell's top is {m['top_above_tool_mm']:.2f} mm above the tool point, not 0.3: the plug is not held as expected")
            fl = self.opening_floor(k, So)
            # both in the tool's y: the shell where it is, the opening where this same picture shows it (if it shows), else where the socket view put it
            st = self.ep.reply(k)["state"]["arm"]
            tool, Rt = np.array(st["tool_point"]), np.array(st["tool_axes_columns"])
            e = np.cross([0, 0, 1.0], [*n, 0.0])
            op3 = np.array(So["opening"])
            same = fl is not None and abs(fl[1] - self.open_W) < 0.7
            target = op3 + (e * fl[0] * MM if same else 0)
            y_open = float((target - tool) @ Rt[:, 1]) / MM
            dy = y_open - m["y_mid_mm"]
            tries.append({"k": k, "shell_y_mm": m["y_mid_mm"], "shell_width_mm": m["width_mm"], "opening_y_mm": y_open, "opening_from": "this picture's depth" if same else "the socket view",
                          "floor": fl, "off_mm": dy})
            if abs(dy) <= 0.10:
                break
            if abs(dy) > 2.5 or i == 2:
                raise NeedTeacher("takeover", ph, f"the held plug is {dy:.2f} mm to the side of the opening and a shift did not bring it in ({tries})")
            k, r, bad = self.moves([{"d": [0, round(dy * MM, 6), 0], "frame": "tool", "speed": 0.004, "max_push_N": 5}, {"wait": 0.5}])
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the sideways shift was stopped: " + bad.get("error", ""))
        pts, who = self.points(ph, k, ["plug_shell_tip", "socket_opening"])   # the small model must see both where the measurements put them
        c = self.ep.cam(k)
        st = self.ep.reply(k)["state"]["arm"]
        tool, Rt = np.array(st["tool_point"]), np.array(st["tool_axes_columns"])
        tip_at = tool + Rt @ np.array([self.tip_from_tool * MM, tries[-1]["shell_y_mm"] * MM, 0.0])
        for nm, X, tolpx in (("plug_shell_tip", tip_at, 45), ("socket_opening", np.array(So["opening"]), 45)):
            if pts[nm] is None or np.linalg.norm(c.project(X)[0] - np.array(pts[nm])) > tolpx:
                self.ask_teacher(ph, k, ["plug_shell_tip", "socket_opening"], f"the {nm} point is not where the measurements put it")
        self.S["line_up"] = {"k": k, "tries": tries, "tool_start": st["tool_point"], "who": who}
        self.log(ph, "in front of the socket", off_mm=[round(t["off_mm"], 3) for t in tries], opening_from=tries[-1]["opening_from"], shell_width_mm=round(tries[-1]["shell_width_mm"], 2))

    def insert(self):
        ph = "6 push in by feel"
        n = np.array([*self.S["socket"]["normal"], 0.0])
        start = np.array(self.S["line_up"]["tool_start"])
        went = lambda r: float((start - np.array(r["state"]["arm"]["tool_point"])) @ n) / MM
        push = lambda r: float(np.linalg.norm(r["state"]["arm"]["push_at_tool_N"]))
        to_wall = 20.0 + self.open_depth                                # tip 20 mm before the face; the wall is open_depth inside
        k, r, bad = self.moves([{"d": [0.016, 0, 0], "frame": "tool", "speed": 0.005, "max_push_N": 5},
                                {"d": [0.006, 0, 0], "frame": "tool", "speed": 0.003, "max_push_N": 5}, {"wait": 0.3}])
        if bad is not None:
            w = went(r)
            self.moves([{"d": [-0.003, 0, 0], "frame": "tool", "speed": 0.003}, {"wait": 0.3}])
            raise NeedTeacher("takeover", ph, f"push met after {w:.1f} mm, at the socket's mouth (it is 20 mm away): not lined up. Backed off 3 mm.")
        k, r, bad = self.moves([{"d": [0.006, 0, 0], "frame": "tool", "speed": 0.003, "max_push_N": 6}, {"wait": 0.3}])
        if bad is not None and went(r) < to_wall - 1.5:
            raise NeedTeacher("takeover", ph, f"push met after {went(r):.1f} mm, inside the socket but {to_wall - went(r):.1f} mm short of its back wall")
        seated = bad is not None
        steps = 0
        while not seated and steps < 2:                                 # the last millimetres in 0.1 mm moves: the first that feels the wall stops the list
            left = to_wall - went(r)
            nmv = int(np.clip((left + 1.2) / 0.1, 8, 34))
            k, r, bad = self.moves([{"d": [0.0001, 0, 0], "frame": "tool", "speed": 0.002, "max_push_N": 3}] * nmv + [{"wait": 0.2}])
            seated, steps = bad is not None, steps + 1
        w, f = went(r), push(r)
        if not seated:
            raise NeedTeacher("takeover", ph, f"went {w:.1f} mm and never felt the back wall (expected at {to_wall:.1f})")
        if abs(w - to_wall) > 1.0:
            raise NeedTeacher("takeover", ph, f"felt a stop after {w:.1f} mm; the back wall should be at {to_wall:.1f} mm")
        back = 0
        while f > 1.0 and back < 4:                                     # let go with almost no push on the plug
            k, r, bad = self.moves([{"d": [-0.00003, 0, 0], "frame": "tool", "speed": 0.002}, {"wait": 0.2}])
            f, back = push(r), back + 1
        self.S["insert"] = {"went_mm": w, "expected_mm": to_wall, "push_at_stop_N": f, "backed_off_steps": back}
        self.log(ph, "at the back wall", went_mm=round(w, 2), expected_mm=round(to_wall, 2), push_N=round(f, 1))

    def release(self):
        ph = "7 let go"
        k, r, bad = self.moves([{"grip_mm": 30}, {"wait": 0.5}, {"d": [0, 0, 0.055], "frame": "world", "speed": 0.01, "max_push_N": 5}, {"wait": 0.3}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "something held the gripper back on the way up: " + bad.get("error", ""))
        self.S["verdict"] = "done"
        self.log(ph, "let go and moved away: believed done")


if __name__ == "__main__":
    recipe_base.main(Usb, "usb")
