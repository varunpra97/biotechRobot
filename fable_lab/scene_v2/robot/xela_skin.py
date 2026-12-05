"""What the LeapXELA hand's 368 three-axis taxels read, from the contacts the simulator reports.

The real sensor (XELA uSkin): small magnets under a soft skin, one three-axis magnetometer under each; the skin's
movement over a taxel is turned into a force along the taxel's z (pressing in) and x, y (shear). Here:

  * every contact the simulator reports on a hand link (a point on the surface and the force there, friction
    included) is shared among the taxels of that link whose spot on the skin is within reach of the point, with
    weights that fall off linearly with distance and add up to one: the taxels together read exactly the force
    that was applied (the same idea as the source project's force-conserving splat onto a skin's vertices);
  * a contact further than the reach from every taxel lands on bare plastic and is read by nothing;
  * each taxel's share is expressed in the taxel's own axes: press = force pushing into the skin (never negative),
    shear x, y along the skin; each is cut off at the sensor's range and rounded to its step.

Not modelled: sensor noise and drift, magnetic cross-talk between neighbouring taxels, the skin's own give
(about 1 mm in, 1.5 mm sideways on the real one), temperature. The reach is an estimate (one and a half pitches).
Nothing here needs the simulator.
"""
from __future__ import annotations

import numpy as np

import hand_xela as HX

REACH = {"4_4": 1.5 * 4.7e-3, "4_6": 1.5 * 7.25e-3, "tip": 0.010}      # how far from its spot a taxel still feels a contact  [estimated]
PAD_THICK = {"4_4": 4.8e-3, "4_6": 4.9e-3}      # the flat pads' thickness (their meshes): the skin's surface is this far out from the pad's back
TIP_DEPTH = 2.2e-3                               # a fingertip taxel's magnet sits about this far under the skin (measured on the mesh)


class Skin:
    def __init__(self, hand):
        self.taxels = HX.taxels(hand)
        n = len(self.taxels)
        self.R = np.array([t["T"][:3, :3] for t in self.taxels])            # taxel axes in the link's frame
        self.spot = np.zeros((n, 3))                                         # the taxel's spot on the skin's surface, link frame
        self.reach = np.zeros(n)
        for i, t in enumerate(self.taxels):
            kind = t["patch"][:3]
            z = t["T"][:3, 2]
            if kind == "tip":
                self.spot[i] = t["T"][:3, 3] + TIP_DEPTH * z
            else:       # the pose files put a flat pad's taxels 5 mm behind the pad's back face; the skin is on the other side
                self.spot[i] = t["T"][:3, 3] + (HX.GRID_Z + PAD_THICK[kind]) * z
            self.reach[i] = REACH[kind]
        self.by_link = {}
        for i, t in enumerate(self.taxels):
            self.by_link.setdefault(t["link"], []).append(i)
        self.by_link = {k: np.array(v) for k, v in self.by_link.items()}
        self.patch_ids = {}
        for i, t in enumerate(self.taxels):
            self.patch_ids.setdefault(t["patch"], []).append(i)
        # where each taxel goes in its patch's map
        self.cell = {}
        for patch, ids in self.patch_ids.items():
            if patch.startswith("tip_"):        # hardware order within a tip = six strips around the finger
                k = 0
                for s, m in enumerate(HX.TIP_STRIPS):
                    for c in range(m):
                        self.cell[ids[k]] = (s, c)
                        k += 1
            else:
                for i in ids:
                    self.cell[i] = (self.taxels[i]["row"], self.taxels[i]["col"])

    def read(self, contacts):
        """contacts: [(link name, point in the link's frame, force ON the hand in the link's frame, newtons)].
        Returns (F, missed): F is (368, 3) = shear x, shear y, press for every taxel in hardware order; missed is
        the total force (N) of contacts that no taxel could feel."""
        F = np.zeros((len(self.taxels), 3))
        missed = 0.0
        for link, p, f in contacts:
            ids = self.by_link.get(link)
            if ids is None:
                missed += float(np.linalg.norm(f))
                continue
            d = np.linalg.norm(self.spot[ids] - np.asarray(p), axis=1)
            w = np.clip(1.0 - d / self.reach[ids], 0.0, None)
            if w.sum() <= 0.0:
                missed += float(np.linalg.norm(f))
                continue
            w /= w.sum()
            fl = np.einsum("nji,j->ni", self.R[ids], np.asarray(f))          # the force in each taxel's own axes
            F[ids, 0] += w * fl[:, 0]
            F[ids, 1] += w * fl[:, 1]
            F[ids, 2] += w * -fl[:, 2]                                        # pushing into the skin is along -z: press is positive
        F[:, 2] = np.clip(F[:, 2], 0.0, HX.TAXEL_RANGE_N)
        F[:, :2] = np.clip(F[:, :2], -HX.TAXEL_RANGE_N, HX.TAXEL_RANGE_N)
        return np.round(F / HX.TAXEL_STEP_N) * HX.TAXEL_STEP_N, missed

    def summary(self, F, link_pose, least=0.02):
        """What to tell the driver: for every patch that feels more than `least` newtons, its total press, total
        shear (size and direction in the frame link_pose is given in), the middle of the pressure, and the map of
        presses. link_pose: {link name: 4x4 pose}."""
        out = {}
        for patch, ids in self.patch_ids.items():
            ids = np.array(ids)
            press = F[ids, 2]
            link = self.taxels[ids[0]]["link"]
            Tw = link_pose[link]
            # forces of all taxels of the patch, in the outer frame, summed
            fw = np.zeros(3)
            for i in ids:
                fw += Tw[:3, :3] @ self.R[i] @ np.array([F[i, 0], F[i, 1], -F[i, 2]])
            if press.sum() < least and np.linalg.norm(fw) < least:
                continue
            e = {"press_N": round(float(press.sum()), 2)}
            if press.sum() > 0:
                c = (self.spot[ids] * press[:, None]).sum(0) / press.sum()
                nrm = (self.R[ids][:, :, 2] * press[:, None]).sum(0)
                nrm = Tw[:3, :3] @ (nrm / max(1e-9, np.linalg.norm(nrm)))        # the skin's outward direction where it is pressed
                sh = fw - (fw @ nrm) * nrm
                e["shear_N"] = round(float(np.linalg.norm(sh)), 2)
                if np.linalg.norm(sh) >= least:
                    e["shear_dir"] = [round(float(v), 2) for v in sh / np.linalg.norm(sh)]
                e["at"] = [round(float(v), 4) for v in (Tw @ np.append(c, 1.0))[:3]]
                e["facing"] = [round(float(v), 2) for v in nrm]
            e["taxels_touched"] = int((press > 0.01).sum())
            e["peak_N"] = round(float(press.max()), 2)
            rows = {}
            for i in ids:
                r, c_ = self.cell[i]
                rows.setdefault(r, {})[c_] = round(float(F[i, 2]), 2)
            e["map_N"] = [[rows[r][c_] for c_ in sorted(rows[r])] for r in sorted(rows)]
            out[self.taxels[ids[0]]["name"]] = e
        return out
