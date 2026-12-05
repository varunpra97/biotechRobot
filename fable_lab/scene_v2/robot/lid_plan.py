"""Plan the two-arm lid opening without the simulator: for a tube position and tab direction, where the robot should
stand on the rail and which posture each arm should start in, so that both tool paths can be followed to the end
without running into a joint limit and with the arms well apart. Kinematics only (fr5_kin, clearance)."""
import math, sys
import numpy as np
from pathlib import Path
HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE)); sys.path.insert(0, str(HERE.parent))
import fr5_kin as K, layout2 as L, reach_check as RC, clearance as CL
from layout2 import P
MM = 0.001
HOOK = np.eye(4); HOOK[:3, 3] = L.HOOK_POINT
S45 = math.sqrt(0.5)
up = np.array([0, 0, 1.0])
margin = lambda q: float(np.minimum(q - K.LO, K.HI - q).min())

def line_ok(arm_base, tool, q, T0, p1, step=0.003):
    """Follow a straight line from pose T0 to position p1 by neighbouring solutions; returns final q or None."""
    d = p1 - T0[:3, 3]
    n = max(1, int(np.linalg.norm(d) / step))
    rng = np.random.default_rng(0)
    for k in range(1, n + 1):
        T = T0.copy(); T[:3, 3] = T0[:3, 3] + d * k / n
        seeds = np.clip(q + rng.normal(0, 0.05, size=(8, 6)) * np.linspace(0, 1, 8)[:, None], K.LO, K.HI)
        s = K.ik(T, tool, arm_base, seeds=seeds, iters=50)
        if len(s) == 0: return None
        s = s[np.argmin(np.abs(s - q).max(axis=1))]
        if np.abs(s - q).max() > 0.35: return None
        q = s
    return q

def check(tab_deg, X, Z, xt, yt, rim):
    d = np.array([math.cos(math.radians(tab_deg)), math.sin(math.radians(tab_deg)), 0.0])
    c = np.array([xt, yt, rim])
    out = {}
    # right arm: gripper over the hinge side
    z = S45 * d - S45 * up; y = np.array([d[1], -d[0], 0.0]); R = np.stack([np.cross(y, z), y, z], axis=1)
    grip = c - (0, 0, 0.0047)
    bR = L.arm_base(1, X, Z, "side")
    T = np.eye(4); T[:3, :3] = R; T[:3, 3] = grip - 0.07 * z + 0.05 * up
    good = []
    for s in K.ik(T, RC.TOOL, bR, n_seeds=128, iters=120, rng=np.random.default_rng(1)):
        if RC.clear(K.fk(s[None], RC.TOOL, bR)[1][0], X, Z): continue
        q = line_ok(bR, RC.TOOL, s, T, grip - 0.07 * z)
        if q is None: continue
        T1 = T.copy(); T1[:3, 3] = grip - 0.07 * z
        q = line_ok(bR, RC.TOOL, q, T1, grip)
        if q is not None: good.append((s, q))
    out["R"] = good
    # left arm: hook from the tab side
    yh, zh = -d, -up; Rl = np.stack([np.cross(yh, zh), yh, zh], axis=1)
    bL = L.arm_base(-1, X, Z, "side")
    T = np.eye(4); T[:3, :3] = Rl; T[:3, 3] = c + 0.03 * d + 0.12 * up
    goodL = []
    for s in K.ik(T, HOOK, bL, n_seeds=128, iters=120, rng=np.random.default_rng(2)):
        if RC.clear(K.fk(s[None], RC.TOOL, bL)[1][0], X, Z): continue
        q, Tc, ok = s, T.copy(), True
        pts = [c + 0.03 * d + 0.0003 * up, c + 0.010 * d + 0.0003 * up, c + 0.010 * d + 0.0043 * up]
        hinge = c - d * 0.0082
        pts += [hinge + 0.0182 * (math.cos(math.radians(a)) * d + math.sin(math.radians(a)) * up) for a in (25, 45, 65, 85, 105)]
        for pt in pts:
            q = line_ok(bL, HOOK, q, Tc, pt)
            if q is None: ok = False; break
            Tc = Tc.copy(); Tc[:3, 3] = pt
        if ok: goodL.append((s, q))
    out["L"] = goodL
    best = None
    for (sr, qr) in good:
        for (sl, ql) in goodL:
            g = min(CL.arm_to_arm(qr, sl, X, Z, "side")[0], CL.arm_to_arm(qr, ql, X, Z, "side")[0])
            if best is None or g > best["gap"]:
                best = {"gap": g, "X": X, "qR": sr.tolist(), "qL": sl.tolist()}
    return best


def plan(tab_deg, xt, yt, rim, Z=1.25, min_gap=0.06):
    """Best standing position and start postures, or None if the arms cannot both do it for this tab direction."""
    best = None
    for dx in (0.10, 0.0, 0.20, -0.10, 0.28, -0.20):
        X = float(np.clip(xt + dx, *L.RAIL_X))
        r = check(tab_deg, X, Z, xt, yt, rim)
        if r and r["gap"] >= min_gap and (best is None or r["gap"] > best["gap"]):
            best = r
            if best["gap"] > 0.10:
                break
    return best

