"""Pipetting into and out of a tube that does not stand straight.

A tube the robot can carry is a free body in a rack slot that is wider than the tube. It has two ways to stand:
balanced upright (how the scene is built), or leaning about 2.8 degrees against the slot wall (how it comes to rest
after any disturbance, and how the robot leaves it when it puts it back). Leaning 2.9 degrees, the opening of the
58 mm tube is 2.9 mm to the side of its base, and the bore is only 3.0 mm in radius.

The pipette expert (simulation/sim/pipette_expert.py) brings the tip straight down over the tube's BASE. On a leaning
tube that is the wall, not the opening:
  run 20261110_102929, step 14: tube put back leaning 2.90 degrees, tip touched the wall the moment it entered
  (0.37 mm overlap = 2.9 mm offset + 0.45 mm tip radius - 3.0 mm bore radius), step failed.
  run 20261110_101605, step 4: tube balanced upright, fell to 2.70 degrees in one control step while the tip was
  inside it, and its rim came to rest against the tip.

Here the tip comes down through the centre of the OPENING instead (re-read once the tip is above it), and a free
tube that is still balanced upright is first tipped to its resting lean, so it cannot fall during a pipetting step.
The tip stays vertical: up to 3.6 degrees of lean the tightest place is still the rim, as on an upright tube.

These replace Expert.aspirate_from_tube / dispense_into_tube for the lab tool only; the expert file is not changed.
"""
from __future__ import annotations

import math

import numpy as np

MIN_CLEARANCE = 0.0001        # m; refuse (before any liquid moves) if the tip would come closer to the wall than this
SETTLE_TILT_DEG = 1.5         # initial tilt given to a balanced tube; it then falls to rest by itself
SETTLE_STEPS = 30             # control steps (2 s) for it to come to rest


def tube_frame(ex, tube):
    """(4x4 pose, centre of the opening, lean in degrees) of a tube, measured now."""
    import pipette_expert as pe
    T = ex.T_of(ex.env.objects[tube]["path"])
    rim = T[:3, 3] + T[:3, 2] * pe.TUBE_RIM
    return T, rim, math.degrees(math.acos(float(np.clip(T[2, 2], -1.0, 1.0))))


def clearance(lean_deg, depth):
    """Smallest gap (m) between a vertical tip and the tube's inner wall, with the tip's axis through the centre of
    the opening and its end `depth` below the rim."""
    import liquids
    import pipette as pm
    import pipette_expert as pe
    t = math.tan(math.radians(lean_deg))
    best = 1.0
    for h in np.linspace(0.0, depth, 40):                       # h: height above the tip's end
        z = pe.TUBE_RIM - (depth - h)                            # the same point's height in the tube
        best = min(best, liquids.TUBE.radius(z) - ((depth - h) * t + pm.tip_outer_r(h)))
    return best


def settle(env, ex, tube):
    """Bring a free tube that is balanced upright to its resting lean. Returns (lean before, lean after)."""
    import lab_scene
    path = env.objects[tube]["path"]
    p = lab_scene.get_prim_world_pose(path)
    R = lab_scene.quat_to_matrix(p[3:7])
    lean0 = math.degrees(math.acos(float(np.clip(R[2, 2], -1.0, 1.0))))
    if lean0 > 1.0:
        return lean0, lean0
    a = math.radians(SETTLE_TILT_DEG)
    Rx = np.array([[1.0, 0.0, 0.0], [0.0, math.cos(a), -math.sin(a)], [0.0, math.sin(a), math.cos(a)]])
    lab_scene.set_prim_world_pose(path, p[:3], lab_scene.matrix_to_quat(Rx @ R))
    env.hold(SETTLE_STEPS)
    return lean0, tube_frame(ex, tube)[2]


def _refuse(lean, depth):
    c = clearance(lean, depth)
    if c >= MIN_CLEARANCE:
        return None
    import pipette_expert as pe
    return pe.Result(False, {"error": "tube leans too far for a vertical tip", "lean_deg": lean,
                             "tip_depth_below_rim_m": depth, "clearance_m": c})


def aspirate_from_tube(ex, tube, vol_ul):
    import lab_scene
    import pipette_expert as pe
    ev0 = len(ex.pip.events)
    L = lab_scene.LIQUIDS[tube]
    v0, t0 = L.volume_ul, ex.pip.tip_volume
    T, rim, lean = tube_frame(ex, tube)
    base = T[:3, 3]
    surf_after = base[2] + L.profile.height(max(v0 - vol_ul, 0.0)) * T[2, 2]
    end_z = max(surf_after - pe.ASPIRATE_BELOW_SURFACE, rim[2] - pe.TIP_DEPTH_RIM_MAX)
    if end_z >= surf_after:
        return pe.Result(False, {"error": "too little liquid for this volume at a safe tip depth",
                                 "surface_after_z": surf_after, "deepest_end_z": rim[2] - pe.TIP_DEPTH_RIM_MAX})
    bad = _refuse(lean, rim[2] - end_z)
    if bad is not None:
        return bad
    tube_path = ex.env.objects[tube]["path"]
    res = ex.go_tip_to([("above_tube", np.array([rim[0], rim[1], rim[2] + 0.03]), pe.FAST)], allow=(tube_path,))
    if not res.success:
        return res
    reach = dict(res.info.get("aim_error_m", {}))
    _, rim, lean = tube_frame(ex, tube)                          # the opening as it is now, tip right above it
    res = ex.go_tip_to([("enter_tube", np.array([rim[0], rim[1], rim[2] - pe.ENTER_DEPTH]), 0.02),
                        ("into_liquid", np.array([rim[0], rim[1], end_z]), 0.01)], allow=(tube_path,))
    if not res.success:
        return res
    reach.update(res.info.get("aim_error_m", {}))
    ex.pip_hold(math.ceil(vol_ul / 400.0 * 15) + 4, plunger=ex.pip.plunger + vol_ul / 1000.0)
    ex.pip_hold(5)
    res = ex.go_tip_to([("withdraw", np.array([rim[0], rim[1], rim[2] + 0.03]), 0.03)], allow=(tube_path,))
    if not res.success:
        return res
    got = ex.pip.tip_volume - t0
    info = {"aspirated_ul": got, "requested_ul": vol_ul, "tube_before_ul": v0, "tube_after_ul": L.volume_ul,
            "tube_lean_deg": lean, "wall_clearance_m": clearance(lean, rim[2] - end_z), "aim_error_m": reach,
            "events": ex.pip.events[ev0:]}
    return pe.Result(abs(got - vol_ul) < 1.0 and not info["events"], info)


def dispense_into_tube(ex, tube):
    import lab_scene
    import pipette_expert as pe
    ev0 = len(ex.pip.events)
    t0 = ex.pip.tip_volume
    depth = 0.010
    _, rim, lean = tube_frame(ex, tube)
    bad = _refuse(lean, depth)
    if bad is not None:
        return bad
    tube_path = ex.env.objects[tube]["path"]
    res = ex.go_tip_to([("above_target", np.array([rim[0], rim[1], rim[2] + 0.03]), pe.FAST)], allow=(tube_path,))
    if not res.success:
        return res
    reach = dict(res.info.get("aim_error_m", {}))
    _, rim, lean = tube_frame(ex, tube)
    res = ex.go_tip_to([("enter_target", np.array([rim[0], rim[1], rim[2] - pe.ENTER_DEPTH]), 0.02),
                        ("into_target", np.array([rim[0], rim[1], rim[2] - depth]), 0.01)], allow=(tube_path,))
    if not res.success:
        return res
    reach.update(res.info.get("aim_error_m", {}))
    L0 = lab_scene.LIQUIDS.get(tube)
    vb = L0.volume_ul if L0 else 0.0
    ex.pip_hold(math.ceil(t0 / 400.0 * 15) + 6, plunger=0.0)
    res = ex.go_tip_to([("withdraw", np.array([rim[0], rim[1], rim[2] + 0.03]), 0.03)], allow=(tube_path,))
    if not res.success:
        return res
    L = lab_scene.LIQUIDS.get(tube)
    info = {"dispensed_ul": t0 - ex.pip.tip_volume, "target": tube, "target_before_ul": vb,
            "target_after_ul": L.volume_ul if L else 0.0, "tube_lean_deg": lean,
            "wall_clearance_m": clearance(lean, depth), "aim_error_m": reach, "events": ex.pip.events[ev0:]}
    ok = L is not None and abs((L.volume_ul - vb) - t0) < 1.0 and ex.pip.tip_volume < 0.5
    return pe.Result(bool(ok) and not info["events"], info)
