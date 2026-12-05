"""The pipette channel on the left arm's tool, in scene 2.

What is physical and what is bookkeeping:
  - the nozzle, its shaft and the ejector fork are parts of the robot (make_robot_urdf.py);
  - a tip goes ON when the nozzle is pushed 4 to 9 mm into its collar, on axis (within 0.8 mm and 4 degrees). From
    then on the tip is carried rigidly by the nozzle (its pose is set every update);
  - a tip comes OFF when the ejector fork has travelled 60% of its stroke: it is let go and falls;
  - liquid is tracked volume, as on the original bench: it moves between the tip and whichever container the tip's
    end is inside. Drawing with the end above the liquid takes in air; pushing out with the end outside any
    container is a spill. Both are logged.
Tips do not collide with the tool, the tubes or the stand (their collision shapes are solid); whether the tip's end
is inside a tube's bore is checked geometrically instead.
"""
from __future__ import annotations

import math

import numpy as np

RATE_UL_S = 150.0
MAX_UL = 200.0
ATTACH_RADIAL, ATTACH_ANGLE_DEG = 0.0008, 4.0


class Pipette2:
    def __init__(self, ls, L, tool_path, tips, containers):
        """tips: {name: prim path}. containers: [{"name", "path", "profile", "liquid"}] (liquid: liquids.LiquidBody)."""
        self.ls, self.L = ls, L
        self.tool_path = tool_path          # the pipette's own prim
        self.tips, self.containers = dict(tips), containers
        self.tip, self.depth, self.used = None, 0.0, set()
        self.volume, self.cmd = 0.0, 0.0
        self.events, self.tip_liquid = [], None

    # ------------------------------------------------------------------ geometry
    def tool(self):
        p = self.ls.get_prim_world_pose(self.tool_path)
        return self.ls.quat_to_matrix(p[3:7]), p[:3]

    def nozzle(self):
        R, p = self.tool()                  # pipette frame: origin at the nozzle's end, +z up its axis
        return p, -R[:, 2]

    def tip_end(self):
        n, z = self.nozzle()
        return n + (self.L.TIP_LENGTH - self.depth) * z, z

    def container_at(self, point):
        for c in self.containers:
            q = self.ls.get_prim_world_pose(c["path"])
            loc = self.ls.quat_to_matrix(q[3:7]).T @ (point - q[:3])
            prof = c["profile"]
            if prof.z[0] - 0.002 <= loc[2] <= prof.z[-1] and math.hypot(loc[0], loc[1]) < prof.radius(loc[2]):
                return c, loc
        return None, None

    def log(self, event, **kw):
        self.events.append({"event": event, **kw})

    # ------------------------------------------------------------------ one simulator update
    def update(self, dt, eject):
        ls, L = self.ls, self.L
        n, z = self.nozzle()
        if self.tip is None:
            for name, path in self.tips.items():
                if name in self.used:
                    continue
                q = ls.get_prim_world_pose(path)
                up = ls.quat_to_matrix(q[3:7])[:, 2]
                v = n - (q[:3] + up * L.TIP_LENGTH)
                depth = -float(v @ up)
                radial = float(np.linalg.norm(v + depth * up))
                ang = math.degrees(math.acos(float(np.clip(-z @ up, -1, 1))))
                if L.NOZZLE_SEAL_DEPTH[0] <= depth <= L.NOZZLE_SEAL_DEPTH[1] and radial <= ATTACH_RADIAL and ang <= ATTACH_ANGLE_DEG:
                    self.tip, self.depth = name, depth
                    self.used.add(name)
                    self.log("tip_on", tip=name, depth_mm=round(depth * 1000, 2), radial_mm=round(radial * 1000, 2))
                    break
        if self.tip is not None:
            if eject:
                path = self.tips[self.tip]
                if self.volume > 0.5:
                    self.log("ejected_with_liquid", volume_ul=round(self.volume, 1))
                ls.set_kinematic(path, False)
                ls.zero_velocity(path)
                self.log("tip_off", tip=self.tip)
                self.tip, self.volume, self.cmd = None, 0.0, 0.0
                if self.tip_liquid is not None:
                    self.tip_liquid.set_volume(0.0)
                    self.tip_liquid = None
                return
            R, _ = self.tool()
            end, _ = self.tip_end()
            ls.set_prim_world_pose(self.tips[self.tip], end, ls.matrix_to_quat(R))
        dv = float(np.clip(self.cmd - self.volume, -RATE_UL_S * dt, RATE_UL_S * dt))
        if abs(dv) < 1e-9:
            return
        if self.tip is None:
            self.log("pipette_without_tip")
            self.cmd = self.volume
            return
        end, _ = self.tip_end()
        c, loc = self.container_at(end)
        if dv > 0:
            take = 0.0
            if c is not None and c["liquid"].volume_ul > 0 and loc[2] < c["profile"].height(c["liquid"].volume_ul):
                take = min(dv, c["liquid"].volume_ul)
                c["liquid"].set_volume(c["liquid"].volume_ul - take)
            if take < dv - 1e-9:
                self.log("aspirated_air", where=c["name"] if c else None)
                self.cmd = self.volume + take          # the plunger moved, but nothing more came in
            self.volume += take
        else:
            give = min(-dv, self.volume)
            self.volume -= give
            if c is not None:
                c["liquid"].set_volume(c["liquid"].volume_ul + give)
            elif give > 1e-9:
                self.log("spilled", volume_ul=round(give, 2))
        if self.tip_liquid is not None:
            self.tip_liquid.set_volume(self.volume)

    def command(self, ul):
        self.cmd = float(np.clip(ul, 0.0, MAX_UL))

    def report(self):
        return {"tip": self.tip, "in_tip_ul": round(self.volume, 1), "tips_used": sorted(self.used),
                "containers_ul": {c["name"]: round(c["liquid"].volume_ul, 1) for c in self.containers}}
