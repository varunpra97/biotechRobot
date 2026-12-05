"""The USB recipe: Fable's proven skills for this task (data/scene_v4/fable/skills.md), written down once as a program
with blanks, and run with the SMALL model filling the blanks. Fable is called only when a check fails.

Who does what in an episode
  small model   says where the plug, its tip, its cable end, the block and the opening are in each picture (vlm_server.py)
  this program  turns those points into measurements against the stated sizes (refine.py), sends the moves that
                skills.md prescribes, and checks every step with numbers the robot has itself (fit quality, sizes,
                agreement between pictures, jaw gap, push)
  Fable         (the teacher) is asked when a check fails: either to answer the small model's question for one
                picture ("point" call), or to take the episode over ("takeover")

It never reads the true positions. It stops with exit code 3 when it needs the teacher, after writing
need_teacher.json; add the answer to teacher_answers.json (or let the teacher finish the episode) and run it again.

    ../.venv-vlm/Scripts/python.exe fable_lab/distill_usb/recipe.py <episode name> [--seed N] [--teacher-only-points]
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import cv2
import numpy as np

import refine
import simctl
import vlmc
from simctl import rot_down, rot_list

MM = 0.001
LESSONS = "--lessons" in sys.argv            # recipe steps added from the teacher's takeover notes (st2_401, st2_406): see first_look
DEV_SEEDS = "--dev-seeds" in sys.argv        # development only: blob-finding seeds instead of the small model (never for results)
GRIP_DIMS, BLOCK_DIMS = (25.0, 16.0, 8.0), (30.0, 40.0, 30.0)
SHELL_MID_X = -18.0          # mm along tool x: the middle of the shell when the grip's middle is at the tool point
TIP_FROM_TOOL = 24.25        # mm: grip half length 12.5 + shell 11.75
STANDOFF = 8.0               # mm in front of the block's face before pushing


class NeedTeacher(Exception):
    def __init__(self, kind, phase, reason, payload=None):
        super().__init__(f"{kind} at {phase}: {reason}")
        self.kind, self.phase, self.reason, self.payload = kind, phase, reason, payload or {}


class Run:
    def __init__(self, D):
        self.ep = simctl.Episode(D)
        self.D = Path(D)
        self.desk = self.ep.desk
        self.sp = self.D / "recipe_state.json"
        self.S = json.loads(self.sp.read_text()) if self.sp.exists() else {"done": [], "log": [], "vlm_calls": 0, "vlm_secs": 0.0, "teacher": [], "who": {}}
        self.answers = {}
        ta = self.D / "teacher_answers.json"                      # cumulative: {"points": {"<k>_<cam>": {name: [u, v] or null}}}
        if ta.exists():
            self.answers = json.loads(ta.read_text())

    # ------------------------------------------------------------------ bookkeeping
    def save(self):
        self.sp.write_text(json.dumps(self.S, indent=1))

    def log(self, phase, msg, **kw):
        self.S["log"].append({"t": round(time.time(), 1), "phase": phase, "msg": msg, **kw})
        print(f"[{phase}] {msg}", {k: v for k, v in kw.items()} if kw else "", flush=True)
        self.save()

    def gray(self, k, cam="W"):
        return cv2.imread(str(self.ep.img_path(k, cam)), 0)

    def moves(self, phase, moves, cams=("W",)):
        k, r = self.ep.moves(moves, cams)
        bad = [x for x in r["results"] if not x.get("ok")]
        return k, r, (bad[0] if bad else None)

    # ------------------------------------------------------------------ the blank the small model fills
    def points(self, phase, k, cam, names):
        """Where are these in picture k? From the teacher's answer for this picture if there is one, else from the small model."""
        key = f"{k}_{cam}"
        if key in self.answers.get("points", {}):
            self.S["who"].setdefault(phase, {})[key] = "teacher"
            return {n: (tuple(p) if p else None) for n, p in self.answers["points"][key].items()}, "teacher"
        if DEV_SEEDS:
            import devseeds
            d = devseeds.seeds(self.gray(k, cam))
            self.S["who"].setdefault(phase, {})[key] = "dev"
            return {n: d.get(n) for n in names}, "dev"
        cache = self.S.setdefault("vlm_answers", {})
        if key not in cache or any(n not in cache[key] for n in names):
            r = vlmc.point(self.ep.img_path(k, cam), names)
            self.S["vlm_calls"] += 1
            self.S["vlm_secs"] += r["secs"]
            cache[key] = {n: (None if p is None else [round(p[0], 1), round(p[1], 1)]) for n, p in r["points"].items()}
        self.S["who"].setdefault(phase, {})[key] = "small"
        return {n: (tuple(cache[key][n]) if cache[key].get(n) else None) for n in names}, "small"

    def ask_teacher(self, phase, k, cam, names, reason):
        """A check failed on the small model's answer for picture k: hand that one question to the teacher."""
        key = f"{k}_{cam}"
        if key in self.answers.get("points", {}):                       # the teacher's own answer failed the check too
            raise NeedTeacher("takeover", phase, f"the check failed on the teacher's points as well ({reason})")
        raise NeedTeacher("point", phase, reason, {"k": k, "cam": cam, "features": names, "picture": str(self.ep.img_path(k, cam))})

    # ------------------------------------------------------------------ measurements with their checks
    def fit_block(self, phase, k, pts, cam="W", yaw_hint=None):
        c, g = self.ep.cam(k, cam), self.gray(k, cam)
        if pts.get("block_top") is None:
            return None, "no block_top point"
        f = refine.box_fit(g, c, pts["block_top"], BLOCK_DIMS, self.desk, yaw_hint=yaw_hint)
        if f is None:
            return None, "no dark patch at the block_top point"
        if f["cut_off"] > 0:
            return None, "block cut off by the picture's edge"
        if f["rms_px"] > 0.8 or f["inliers"] < 0.55:
            return None, f"a 30x40x30 box does not fit the patch at the point (misfit {f['rms_px']:.2f} px, {f['inliers']:.0%} of the outline)"
        return f, None

    def fit_grip(self, phase, k, pts, cam="W", tip_hint=None):
        """The plug on the desk, from the small model's points: grip + strain relief fitted to the black patch at plug_grip. Which
        end is the tip comes from the outline (the relief is at the cable end) and must not contradict the tip / cable points."""
        c, g = self.ep.cam(k, cam), self.gray(k, cam)
        if pts.get("plug_grip") is None:
            return None, "no plug_grip point"
        u, v = pts["plug_grip"]
        if not (0 <= int(v) < g.shape[0] and 0 <= int(u) < g.shape[1]) or g[int(v), int(u)] > 95:
            return None, "the plug_grip point is not on a black patch"
        f = refine.plug_fit(g, c, pts["plug_grip"], self.desk, yaw_hint=None if tip_hint is None else float(np.arctan2(tip_hint[1], tip_hint[0])))
        if f is None:
            return None, "no black patch at the plug_grip point"
        if f["cut_off"] > 0:
            return None, "plug cut off by the picture's edge"
        if f["rms_px"] > 1.1 or f["inliers"] < 0.5:
            return None, f"the plug's shape does not fit the patch at the point (misfit {f['rms_px']:.2f} px, {f['inliers']:.0%} of the outline)"
        ax = np.array([np.cos(f["yaw"]), np.sin(f["yaw"])])
        ctr = np.array([f["x"], f["y"]])
        votes = []
        for n, z, sgn in (("plug_tip", self.desk + 6.25 * MM, 1), ("plug_cable", self.desk + 5 * MM, -1)):
            if pts.get(n) is not None:
                d = float((c.on_plane_z(*pts[n], z)[:2] - ctr) @ ax) / MM
                if abs(d) > 6:
                    votes.append(sgn * np.sign(d))
        f["points_agree"] = bool(votes) and all(v > 0 for v in votes)
        if tip_hint is None:
            if LESSONS and len(votes) == 2 and all(v < 0 for v in votes) and f["flip_ratio"] < 1.25:
                # LESSON (point call of st3_407: the teacher's points were the small model's): both points say the plug lies the
                # other way round and the outline cannot tell (a plug seen end-on hides its strain relief). Follow the points and
                # fit again that way round; the close views and the held shell re-check it later.
                f2 = refine.plug_fit(g, c, pts["plug_grip"], self.desk, yaw_hint=float(f["yaw"] + np.pi))
                if f2 is not None and f2["cut_off"] == 0 and f2["rms_px"] <= 1.1 and f2["inliers"] >= 0.5:
                    f2["points_agree"], f2["tip_dir"] = True, [float(np.cos(f2["yaw"])), float(np.sin(f2["yaw"]))]
                    self.S.setdefault("lessons_used", []).append("took the plug's direction from the tip and cable points where its outline was unclear")
                    return f2, None
            if votes and not all(v > 0 for v in votes) and f["flip_ratio"] < 1.25:
                return None, "the tip and cable points contradict the plug's outline, and the outline is not clear enough to overrule them"
            if not votes and f["flip_ratio"] < 1.15:
                return None, "cannot tell the plug's tip end from its cable end"
        f["tip_dir"] = ax.tolist()
        return f, None

    # ------------------------------------------------------------------ phases
    def first_look(self):
        ph = "1 first look"
        k, r = self.ep.look(("W", "T"))
        names = ["plug_grip", "plug_tip", "plug_cable", "block_top", "opening"]
        pts, who = self.points(ph, k, "W", names)
        blk, why = self.fit_block(ph, k, pts)
        if blk is None:
            self.ask_teacher(ph, k, "W", names, "block: " + why)
        grip, why = self.fit_grip(ph, k, pts)
        if grip is None and "cut off" in why and LESSONS and pts.get("plug_grip") is not None:
            # LESSON (takeover of st2_406): the plug lies partly outside the first picture. Go and look straight at the place the
            # small model pointed to, turned by its rough tip and cable points, and ask again there.
            c = self.ep.cam(k, "W")
            P = c.on_plane_z(*pts["plug_grip"], self.desk + 8 * MM)
            d = None
            if pts.get("plug_tip") is not None and pts.get("plug_cable") is not None:
                d = (c.on_plane_z(*pts["plug_cable"], self.desk + 5 * MM) - c.on_plane_z(*pts["plug_tip"], self.desk + 6 * MM))[:2]
            if d is None or np.linalg.norm(d) < 0.01:
                d = np.array([0.0, -1.0])
            for xd in (d, -d):
                k2, r2, bad = self.moves(ph, [{"to": [round(float(P[0]), 4), round(float(P[1]), 4), round(self.desk + 0.085, 4)], "rot": rot_list(rot_down(xd)), "joints": True}, {"wait": 0.6}])
                if bad is None:
                    break
            if bad is not None:
                raise NeedTeacher("takeover", ph, "the plug is cut off by the edge of the first picture and the arm cannot get over it to look: " + bad.get("error", ""))
            pts2, who2 = self.points(ph, k2, "W", ["plug_grip", "plug_tip", "plug_cable"])
            grip, why = self.fit_grip(ph, k2, pts2)
            if grip is None:
                self.ask_teacher(ph, k2, "W", ["plug_grip", "plug_tip", "plug_cable"], "plug (second look): " + why)
            self.S.setdefault("lessons_used", []).append("looked again over a plug cut off by the first picture")
        elif grip is None and "cut off" in why:
            raise NeedTeacher("takeover", ph, "the plug is cut off by the edge of the first picture; the recipe has no step to bring it into view")
        if grip is None:
            self.ask_teacher(ph, k, "W", names, "plug: " + why)
        # which upright face has the opening: the one whose middle the opening point is nearest
        c = self.ep.cam(k, "W")
        if pts.get("opening") is None and LESSONS:
            # LESSON (takeover of st2_401): the small model says the opening is not in this picture, so it is on the 40 mm face
            # that is turned away from the camera. Take that face; the socket step's views then have to show the opening there
            # (the small model must find it on that face in each of them, or the teacher is called).
            away = []
            for sgn in (1, -1):
                n = sgn * np.array([np.cos(blk["yaw"]), np.sin(blk["yaw"]), 0.0])
                fc = np.array([blk["x"], blk["y"], self.desk + 15 * MM]) + n * 15 * MM
                away.append((float((c.p - fc) @ n), n))
            away.sort(key=lambda t: t[0])
            self.S["rough"] = {"block": [blk["x"], blk["y"], blk["yaw"]], "normal": away[0][1][:2].tolist(), "grip": [grip["x"], grip["y"]], "tip_dir": grip["tip_dir"], "k": k}
            self.S.setdefault("lessons_used", []).append("took the face turned away from the first look as the socket's face")
            self.log(ph, "found the plug and the block; opening not in view, taken to be on the far face", who=who)
            return
        if pts.get("opening") is None:
            # the block and the plug were found, and the small model says the opening is not in this picture: it faces away from
            # the camera. The recipe has no step for going round the block to find it: that is the teacher's.
            raise NeedTeacher("takeover", ph, "the small model sees no opening in the first look (the block's face with the socket is turned away); the recipe has no search step")
        cand = []
        for sgn in (1, -1):
            n = sgn * np.array([np.cos(blk["yaw"]), np.sin(blk["yaw"]), 0.0])
            fc = np.array([blk["x"], blk["y"], self.desk + 15 * MM]) + n * 15 * MM
            cand.append((float(np.linalg.norm(c.project(fc)[0] - np.array(pts["opening"]))), n))
        cand.sort(key=lambda t: t[0])
        if cand[0][0] > 25 or cand[0][0] > 0.5 * cand[1][0]:
            self.ask_teacher(ph, k, "W", names, f"the opening point is {cand[0][0]:.0f} px from the nearest face middle: cannot tell which face has the opening")
        self.S["rough"] = {"block": [blk["x"], blk["y"], blk["yaw"]], "normal": cand[0][1][:2].tolist(), "grip": [grip["x"], grip["y"]], "tip_dir": grip["tip_dir"], "k": k}
        self.log(ph, "found the plug and the socket block", who=who, block_fit_px=round(blk["rms_px"], 2), grip_fit_px=round(grip["rms_px"], 2))

    def socket(self):
        ph = "2 measure the socket"
        R0 = self.S["rough"]
        n = np.array([*R0["normal"], 0.0])
        e = np.cross([0, 0, 1.0], n)
        op = np.array([R0["block"][0], R0["block"][1], 0.0]) + n * 15 * MM
        if LESSONS and "face_found" not in self.S:
            # LESSON (takeover of st2_401, point call of st3_408): do not trust the first look for WHICH face has the socket.
            # Stand in front of a face, ask the small model; if it sees no opening there, go to the next face round the block.
            tried = self.S.setdefault("face_search", [])
            yaw0 = float(np.arctan2(n[1], n[0]))
            for turn in (0.0, np.pi, np.pi / 2, -np.pi / 2):
                if any(abs(t["turn"] - turn) < 1e-6 for t in tried):
                    continue
                m = np.array([np.cos(yaw0 + turn), np.sin(yaw0 + turn), 0.0])
                half = 15.0 if abs(np.sin(turn)) < 0.5 else 20.0
                p = np.array([R0["block"][0], R0["block"][1], 0.0]) + m * (half - 20.0) * MM
                k, r, bad = self.moves(ph, [{"to": [round(float(p[0]), 4), round(float(p[1]), 4), round(self.desk + 0.080, 4)], "rot": rot_list(rot_down(-m[:2])), "joints": True}, {"wait": 0.6}])
                rec = {"turn": float(turn), "k": k, "ok": bad is None, "seen": False}
                tried.append(rec)
                self.save()
                if bad is not None:
                    continue
                pts, who = self.points(ph, k, "W", ["block_top", "opening"])
                c = self.ep.cam(k)
                fc = np.array([R0["block"][0], R0["block"][1], self.desk + 15 * MM]) + m * half * MM
                if pts.get("opening") is not None and np.linalg.norm(c.project(fc)[0] - np.array(pts["opening"])) < 45:
                    rec["seen"] = True
                    n = m
                    break
            self.save()
            if not any(t["seen"] for t in tried):
                raise NeedTeacher("takeover", ph, "went round the block and the small model saw the opening on none of the faces it could reach")
            self.S["face_found"] = {"normal": n[:2].tolist(), "looks": len(tried)}
            R0["normal"] = n[:2].tolist()
            if len(tried) > 1:
                self.S.setdefault("lessons_used", []).append(f"went round the block to find the socket's face ({len(tried)} looks)")
            e = np.cross([0, 0, 1.0], n)
            op = np.array([R0["block"][0], R0["block"][1], 0.0]) + n * 15 * MM
            self.save()
        prog = self.S.setdefault("socket_views", {})
        # three views of the whole block from above and in front, then four close on the opening from both sides
        tour = [("a", -20, 0, 80), ("b", -10, 20, 75), ("g", -25, -20, 85), ("c", -8, 42, 50), ("d", -8, -42, 50), ("e", -8, 78, 50), ("f", -5, -75, 50)]
        for tag, a, b, h in tour:
            if tag in prog:
                continue
            p = op + n * a * MM + e * b * MM
            k, r, bad = self.moves(ph, [{"to": [round(float(p[0]), 4), round(float(p[1]), 4), round(self.desk + h * MM, 4)], "rot": rot_list(rot_down(-n[:2])), "joints": True}, {"wait": 0.6}])
            prog[tag] = {"k": k, "ok": bad is None}
            self.save()
        fits = []
        for tag in ("a", "b", "g"):
            v = prog[tag]
            if not v["ok"]:
                continue
            k = v["k"]
            c = self.ep.cam(k)
            names = ["block_top", "opening"]
            pts, who = self.points(ph, k, "W", names)
            blk, why = self.fit_block(ph, k, pts, yaw_hint=float(np.arctan2(n[1], n[0])) if LESSONS else None)
            v["who"] = who
            if blk is None:
                self.ask_teacher(ph, k, "W", names, "block: " + why)
            yaw = blk["yaw"] if np.array([np.cos(blk["yaw"]), np.sin(blk["yaw"])]) @ n[:2] > 0 else blk["yaw"] + np.pi
            fc = np.array([blk["x"], blk["y"], self.desk + 15 * MM]) + np.array([np.cos(yaw), np.sin(yaw), 0]) * 15 * MM
            if pts.get("opening") is None or np.linalg.norm(c.project(fc)[0] - np.array(pts["opening"])) > 30:
                self.ask_teacher(ph, k, "W", names, "the opening point is not on the face that the first look found")
            v["block"] = [blk["x"], blk["y"], float(np.arctan2(np.sin(yaw), np.cos(yaw)))]
            fits.append(v["block"])
        if len(fits) < 2:
            raise NeedTeacher("takeover", ph, "fewer than two whole views of the block")
        F = np.array(fits)
        yaw = float(np.arctan2(np.sin(F[:, 2]).mean(), np.cos(F[:, 2]).mean()))
        spread = [float(np.ptp(F[:, 0]) / MM), float(np.ptp(F[:, 1]) / MM), float(np.degrees(np.ptp(np.unwrap(F[:, 2]))))]
        if max(spread[:2]) > 0.8 or spread[2] > 0.8:
            raise NeedTeacher("takeover", ph, f"the views of the block disagree (x {spread[0]:.2f} mm, y {spread[1]:.2f} mm, turn {spread[2]:.2f} deg)")
        n = np.array([np.cos(yaw), np.sin(yaw), 0.0])
        e = np.cross([0, 0, 1.0], n)
        fp = np.array([F[:, 0].mean(), F[:, 1].mean(), 0.0]) + n * 15 * MM
        lips = []
        for tag, v in prog.items():
            if not v["ok"]:
                continue
            k = v["k"]
            c, g = self.ep.cam(k), self.gray(k)
            if tag in ("c", "d", "e", "f"):
                # close views: the small model has to find the opening; it must be where the block's measured face puts it
                pts, who = self.points(ph, k, "W", ["opening"])
                v["who"] = who
                if pts.get("opening") is None or np.linalg.norm(c.project(np.array([fp[0], fp[1], self.desk + 15 * MM]))[0] - np.array(pts["opening"])) > 40:
                    self.ask_teacher(ph, k, "W", ["opening"], "the opening point is not where the measured block face puts the opening")
            rs = [refine.lips_centre(g, c, fp, n, self.desk + dz * MM) for dz in (14.0, 14.5, 15.0, 15.5)]
            rs = [r for r in rs if r is not None]
            if len(rs) >= 3:
                side, front = float((c.p - fp) @ e), float((c.p - fp) @ n)
                lips.append((side / front, float(np.mean([r["centre_mm"] for r in rs])), float(np.mean([r["width_mm"] for r in rs]))))
        if len(lips) < 3 or min(t for t, _, _ in lips) > -0.1 or max(t for t, _, _ in lips) < 0.1:
            raise NeedTeacher("takeover", ph, f"the opening's rim was measured in only {len(lips)} views, or from one side only")
        Lp = np.array(lips)
        A = np.stack([np.ones(len(Lp)), Lp[:, 0]], axis=1)
        coef, *_ = np.linalg.lstsq(A, Lp[:, 1], rcond=None)
        resid = float(np.std(Lp[:, 1] - A @ coef))
        width = float(np.median(Lp[:, 2]))
        if resid > 0.15 or not (14.2 < width < 15.3):
            raise NeedTeacher("takeover", ph, f"the rim measurement does not hold together (scatter {resid:.2f} mm, rim width {width:.2f} mm)")
        opening = fp + e * coef[0] * MM
        self.S["socket"] = {"block_xy": [float(F[:, 0].mean()), float(F[:, 1].mean())], "opening": [float(opening[0]), float(opening[1]), self.desk + 15 * MM], "normal": n[:2].tolist(), "yaw_deg": float(np.degrees(yaw)),
                            "off_block_middle_mm": float(coef[0]), "rim_in_front_of_face_mm": float(-coef[1]), "views_block": len(fits), "views_rim": len(lips),
                            "spread": spread, "rim_scatter_mm": resid, "rim_width_mm": width}
        self.log(ph, "socket measured", **{k: (round(v, 3) if isinstance(v, float) else v) for k, v in self.S["socket"].items() if k not in ("opening", "normal", "block_xy")})

    def plug(self):
        ph = "3 measure the plug"
        R0 = self.S["rough"]
        ctr, tip = np.array(R0["grip"]), np.array(R0["tip_dir"])
        names = ["plug_grip", "plug_tip", "plug_cable"]
        fits = []
        prog = self.S.setdefault("plug_views", {})
        for i in range(2):
            tag = f"v{i}"
            if tag not in prog:
                k, r, bad = self.moves(ph, [{"to": [round(float(ctr[0]), 4), round(float(ctr[1]), 4), round(self.desk + 0.080, 4)], "rot": rot_list(rot_down(-tip)), "joints": True},
                                            {"grip_mm": 40}, {"wait": 0.6}])
                if bad is not None and LESSONS:
                    # skills.md: a refused pose may be reachable a half turn round. For LOOKING at the plug either way round will do.
                    k, r, bad = self.moves(ph, [{"to": [round(float(ctr[0]), 4), round(float(ctr[1]), 4), round(self.desk + 0.080, 4)], "rot": rot_list(rot_down(tip)), "joints": True},
                                                {"grip_mm": 40}, {"wait": 0.6}])
                if bad is not None:
                    raise NeedTeacher("takeover", ph, "cannot reach the view over the plug: " + bad.get("error", ""))
                prog[tag] = {"k": k}
                self.save()
            k = prog[tag]["k"]
            pts, who = self.points(ph, k, "W", names)
            f, why = self.fit_grip(ph, k, pts, tip_hint=tip)
            if f is None:
                self.ask_teacher(ph, k, "W", names, "plug: " + why)
            prog[tag]["fit"] = [f["x"], f["y"], f["yaw"]]
            prog[tag]["who"] = who
            fits.append(f)
            ctr, tip = np.array([f["x"], f["y"]]), np.array(f["tip_dir"])
        dv = (np.array([fits[0]["x"], fits[0]["y"]]) - np.array([fits[1]["x"], fits[1]["y"]])) / MM
        d_along, d = float(abs(dv @ tip)), float(abs(dv @ np.array([-tip[1], tip[0]])))
        dyaw = float(np.degrees(abs(np.arctan(np.tan(fits[0]["yaw"] - fits[1]["yaw"])))))
        # Across the plug the two views must agree closely (the jaws close across it). Along it the outline fit is loose by a few
        # mm (the shell hides the grip's front edge) and it matters little: the jaws can hold the grip anywhere along its 25 mm and
        # the depth of the push is found by feel. (ev1_202 was handed to the teacher for 2.6 mm ALONG and 0.05 mm across.)
        if d > 1.0 or d_along > 5.0 or dyaw > 3.0:
            raise NeedTeacher("takeover", ph, f"two views of the plug disagree ({d:.1f} mm across, {d_along:.1f} mm along, {dyaw:.1f} deg)")
        self.S["plug"] = {"last_k_on_desk": int(max(v["k"] for v in prog.values())), "grip": [float(ctr[0]), float(ctr[1])], "tip_dir": tip.tolist(), "views_disagree_mm": d, "views_disagree_along_mm": d_along, "views_disagree_deg": dyaw}
        self.log(ph, "plug measured", views_disagree_mm=round(d, 2), views_disagree_deg=round(dyaw, 2))

    def grasp(self):
        ph = "4 pick the plug up"
        P = self.S["plug"]
        c, tip = np.array(P["grip"]), np.array(P["tip_dir"])
        rot = rot_list(rot_down(-tip))
        xy = [round(float(c[0]), 4), round(float(c[1]), 4)]
        # (st3_406: coming from a view taken a half turn round, a straight-line move with the turn in it ran into a joint limit two
        # steps from the end. With the lessons on, the gripper is brought over the plug by turning the joints, as for any transfer.)
        k, r, bad = self.moves(ph, [{"to": [*xy, round(self.desk + 0.050, 4)], "rot": rot, **({"joints": True} if LESSONS else {})}, {"grip_mm": 30},
                                    {"to": [*xy, round(self.desk + 0.006, 4)], "speed": 0.01, "max_push_N": 5},
                                    {"grip_mm": 20}, {"grip_mm": 17}, {"grip_mm": 16.3}, {"grip_mm": 15.8}, {"wait": 0.5}])
        g = r["state"]["gripper"]
        if bad is not None or not (15.3 < g["between_jaw_faces_mm"] < 16.6) or g["finger_push_N"][0] < 6:
            raise NeedTeacher("takeover", ph, f"the grip does not feel right (jaws {g['between_jaw_faces_mm']} mm apart, push {g['finger_push_N'][0]} N, {bad.get('error', '') if bad else 'moves ok'})")
        k, r, bad = self.moves(ph, [{"d": [0, 0, 0.03], "frame": "world", "speed": 0.01}, {"wait": 0.6}])
        g = r["state"]["gripper"]
        if bad is not None or not (15.3 < g["between_jaw_faces_mm"] < 16.6) or g["finger_push_N"][0] < 6:
            raise NeedTeacher("takeover", ph, "the plug was lost on the lift")
        self.S["grasp"] = {"k": k, "jaws_mm": g["between_jaw_faces_mm"], "finger_push_N": g["finger_push_N"][0]}
        self.log(ph, "plug held", **self.S["grasp"])

    def in_hand(self, k, ph):
        st = self.ep.reply(k)["state"]
        return refine.shell_in_hand(self.gray(k), self.ep.cam(k), st["arm"]["tool_point"], st["arm"]["tool_axes_columns"])

    def approach(self):
        ph = "5 line up with the socket"
        m = self.in_hand(self.S["grasp"]["k"], ph)
        if m is None or not (11.7 < m["width_mm"] < 12.4):
            raise NeedTeacher("takeover", ph, f"cannot measure the shell in the jaws ({m})")
        # The shell's sideways place is read where it was measured (the middle of the stations): that figure repeats to 0.01 mm
        # between pictures of one grip. Its slope does not (a 5 mm baseline: -0.1 to -0.5 deg for the same grip in insert_01),
        # so the shell is taken to lie along the jaws, as flat jaws on a flat grip leave it, unless the slope is gross.
        x_mid = float(np.mean(m["x_range_mm"]))
        y_mid = m["y_at_0_mm"] + m["slope"] * x_mid
        yaw_in_hand = 0.0
        if abs(y_mid) > 2.0 or abs(m["yaw_deg"]) > 2.5:
            raise NeedTeacher("takeover", ph, f"the plug sits crooked in the jaws ({y_mid:.2f} mm, {m['yaw_deg']:.1f} deg)")
        So = self.S["socket"]
        n = np.array(So["normal"])
        op = np.array(So["opening"][:2])
        # tool x such that the shell's own line (1, slope) points along n; with the tool pointing down, a turn of the tool by +a
        # about the world's z turns the shell's line with it
        a_n = np.arctan2(n[1], n[0])
        R0 = rot_down([1.0, 0.0])
        u0 = R0[:2, 0] * np.cos(yaw_in_hand) + R0[:2, 1] * np.sin(yaw_in_hand)       # the shell line's direction when tool x = world x
        phi = a_n - np.arctan2(u0[1], u0[0])
        xdir = np.array([np.cos(phi), np.sin(phi)])
        R = rot_down(xdir)
        t = (STANDOFF + TIP_FROM_TOOL) * MM
        tp = op + n * t - R[:2, 1] * (y_mid * MM)
        z_carry, z_in = self.desk + 0.050, self.desk + 0.017
        out = op + n * 0.110
        k, r, bad = self.moves(ph, [{"to": [round(float(out[0]), 4), round(float(out[1]), 4), round(z_carry, 4)], "rot": rot_list(R), "joints": True},
                                    {"to": [round(float(tp[0]), 5), round(float(tp[1]), 5), round(z_carry, 4)], "speed": 0.02},
                                    {"to": [round(float(tp[0]), 5), round(float(tp[1]), 5), round(z_in, 4)], "speed": 0.005, "max_push_N": 4}, {"wait": 0.6}])
        if bad is not None:
            raise NeedTeacher("takeover", ph, "could not get in front of the socket: " + bad.get("error", ""))
        m2 = self.in_hand(k, ph)
        slip = None if m2 is None else abs((m2["y_at_0_mm"] + m2["slope"] * float(np.mean(m2["x_range_mm"]))) - y_mid)
        if slip is not None and slip > 0.25:
            raise NeedTeacher("takeover", ph, f"the plug moved in the jaws on the way ({slip:.2f} mm)")
        self.S["approach"] = {"k": k, "shell_off_mm": float(y_mid), "shell_yaw_deg": m["yaw_deg"], "yaw_used_deg": float(np.degrees(yaw_in_hand)), "shell_width_mm": m["width_mm"],
                              "moved_in_jaws_mm": slip, "tool_start": r["state"]["arm"]["tool_point"]}
        self.log(ph, "in front of the socket", **{k_: (round(v, 3) if isinstance(v, float) else v) for k_, v in self.S["approach"].items() if k_ != "tool_start"})

    def insert(self):
        ph = "6 push in by feel"
        n = np.array([*self.S["socket"]["normal"], 0.0])
        start = np.array(self.S["approach"]["tool_start"])
        went = lambda r: float((start - np.array(r["state"]["arm"]["tool_point"])) @ n) / MM
        axial = lambda r: abs(float(np.array(r["state"]["arm"]["push_at_tool_N"]) @ n))
        lateral = lambda r: float(np.linalg.norm(np.array(r["state"]["arm"]["push_at_tool_N"]) - (np.array(r["state"]["arm"]["push_at_tool_N"]) @ n) * n))
        k, r, bad = self.moves(ph, [{"d": [-0.016, 0, 0], "frame": "tool", "speed": 0.002, "max_push_N": 5}, {"wait": 0.3}])
        w = went(r)
        if bad is not None and w < STANDOFF + 6.0:
            # skills.md: any push before the shell is well in means it is not lined up. The sideways correction is unproven: teacher.
            self.moves(ph, [{"d": [0.004, 0, 0], "frame": "tool", "speed": 0.002}, {"wait": 0.3}])
            raise NeedTeacher("takeover", ph, f"push met after only {w:.1f} mm (the mouth is {STANDOFF:.0f} mm away): not lined up. Push was {r['state']['arm']['push_at_tool_N']} N. Backed off 4 mm.")
        seated = bad is not None                                      # stopped on push, deep enough: the back wall came early
        steps = 0
        while not seated and steps < 3:
            k, r, bad = self.moves(ph, [{"d": [-0.005, 0, 0], "frame": "tool", "speed": 0.001, "max_push_N": 6}, {"wait": 0.3}])
            seated, steps = bad is not None, steps + 1
        w, ax, lat = went(r), axial(r), lateral(r)
        if not seated:
            raise NeedTeacher("takeover", ph, f"went {w:.1f} mm and never met the back wall")
        if lat > max(3.0, 0.5 * ax) or not (STANDOFF + 6.0 <= w <= STANDOFF + 15.0):
            raise NeedTeacher("takeover", ph, f"stopped after {w:.1f} mm with a push of {ax:.1f} N along and {lat:.1f} N across: not a clean stop on the back wall")
        self.S["insert"] = {"went_mm": w, "push_along_N": ax, "push_across_N": lat}
        self.log(ph, "stopped on the back wall", went_mm=round(w, 2), push_along_N=round(ax, 1), push_across_N=round(lat, 1))

    def release(self):
        ph = "7 let go"
        k, r, bad = self.moves(ph, [{"grip_mm": 17}, {"grip_mm": 30}, {"wait": 0.5}])
        k, r, bad = self.moves(ph, [{"d": [0, 0, 0.045], "frame": "world", "speed": 0.01, "max_push_N": 5}, {"wait": 0.5}], cams=("W", "T"))
        if bad is not None:
            raise NeedTeacher("takeover", ph, "something held the gripper back on the way up: " + bad.get("error", ""))
        self.S["verdict"] = "done"
        self.log(ph, "let go and moved away: believed done")

    PHASES = ["first_look", "socket", "plug", "grasp", "approach", "insert", "release"]

    def run(self):
        for name in self.PHASES:
            if name in self.S["done"]:
                continue
            try:
                getattr(self, name)()
            except NeedTeacher as nt:
                rec = {"kind": nt.kind, "phase": nt.phase, "reason": nt.reason, **nt.payload, "commands_so_far": self.ep.next_k()}
                self.S["teacher"].append(rec)
                self.save()
                (self.D / "need_teacher.json").write_text(json.dumps(rec, indent=1))
                print("NEED TEACHER:", json.dumps(rec), flush=True)
                return 3
            self.S["done"].append(name)
            self.save()
        self.ep.send({"op": "quit"})
        print("RECIPE DONE", json.dumps({"vlm_calls": self.S["vlm_calls"], "teacher_calls": len(self.S["teacher"]), "commands": self.ep.next_k()}), flush=True)
        return 0


def main():
    name = sys.argv[1]
    D = simctl.EPISODES / name
    if not (D / "task.json").exists():
        seed = int(sys.argv[sys.argv.index("--seed") + 1])
        busy, why = simctl.gpu_busy()
        if busy and "--force" not in sys.argv:
            sys.exit("GPU busy: " + why)
        simctl.start_server(name, seed, wide="--wide" in sys.argv)
    sys.exit(Run(D).run())


if __name__ == "__main__":
    main()
