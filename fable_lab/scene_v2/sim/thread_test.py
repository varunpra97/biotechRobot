"""A keeper's test of the screw cap's thread: put a torque on the cap and see how far it turns.

The tube is held still (made kinematic), nothing touches the cap. Run with THREAD_TEST_STEADY=1 (the torque is then
the simulator's own force attribute, acting in every physics step; without it the torque is a pair of forces that
acts in one physics step per update and reads about a fifth).

What it is good for: showing that the spring answers in proportion, that the thread holds below its breaking
torque, lets go above it, and that a loosened cap holds below its running torque and turns above it. With the
cap's and tube's real turning inertia (about 1e-8 kg m2) it showed the fault found on 2026-11-11: no answer at all.

What it is NOT good for: the size of the torque. A torque of T put on through the force attribute moves the
spring as far as 0.55 T does when it comes from fingers (whose contact forces were checked against a known
weight). The thread is calibrated to the fingers (scene2.THREAD_K_CAL), so here it breaks loose at about
220 "mN m" as this test counts them.

    THREAD_TEST_STEADY=1 ../.venv-isaac/Scripts/python.exe fable_lab/scene_v2/sim/thread_test.py --out <any folder>
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import scene2 as S2  # noqa: E402  (starts the simulator)

import numpy as np  # noqa: E402

ls, app = S2.ls, S2.app


def main():
    import omni.timeline
    import isaacsim.core.experimental.utils.stage as stage_utils
    from pxr import Gf, PhysxSchema, UsdPhysics

    S2.build_bench("uncap")
    stage = stage_utils.get_current_stage()
    s = S2.SCREWS[0]
    UsdPhysics.RigidBodyAPI(stage.GetPrimAtPath(s["tube"])).CreateKinematicEnabledAttr(True)
    import os
    if os.environ.get("THREAD_TEST_INERTIA"):       # try the cap with another turning inertia (kg m2 about each axis)
        v = float(os.environ["THREAD_TEST_INERTIA"])
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(s["cap"])).CreateDiagonalInertiaAttr(Gf.Vec3f(v, v, v))
        print(f"THREAD TEST cap inertia set to {v:g} kg m2", flush=True)
    if os.environ.get("THREAD_TEST_MASS"):
        UsdPhysics.MassAPI.Apply(stage.GetPrimAtPath(s["cap"])).GetMassAttr().Set(float(os.environ["THREAD_TEST_MASS"]))
        print(f"THREAD TEST cap mass set to {os.environ['THREAD_TEST_MASS']} kg", flush=True)
    # a body that touches nothing and has no weight, with the cap's mass and inertia: to check the test's own torque
    ls._box("/World/Probe", (0.01, 0.01, 0.01), (0.3, 0.2, 1.4), "gray")
    ls.make_rigid_body("/World/Probe", 0.0006, kinematic=False)
    pp = stage.GetPrimAtPath("/World/Probe")
    UsdPhysics.MassAPI.Apply(pp).CreateDiagonalInertiaAttr(Gf.Vec3f(S2.THREAD_INERTIA, S2.THREAD_INERTIA, S2.THREAD_INERTIA))
    prb = PhysxSchema.PhysxRigidBodyAPI.Apply(pp)
    prb.CreateDisableGravityAttr(True)
    prb.CreateAngularDampingAttr(0.0)
    pf = PhysxSchema.PhysxForceAPI.Apply(pp)
    pf.CreateTorqueAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    pf.CreateModeAttr("force")
    pf.CreateWorldFrameEnabledAttr(True)
    pf.CreateForceEnabledAttr(True)
    omni.timeline.get_timeline_interface().play()
    for _ in range(30):
        app.update()
    def probe_yaw():
        R = ls.quat_to_matrix(ls.get_prim_world_pose("/World/Probe")[3:7])
        return math.degrees(math.atan2(R[1, 0], R[0, 0]))

    tq_, n_ = 0.0005, 30
    pf.GetTorqueAttr().Set(Gf.Vec3f(0.0, 0.0, tq_))
    tot, last_ = 0.0, probe_yaw()
    for _ in range(n_):
        app.update()
        y = probe_yaw()
        tot += (y - last_ + 180.0) % 360.0 - 180.0
        last_ = y
    pf.GetTorqueAttr().Set(Gf.Vec3f(0.0, 0.0, 0.0))
    want = math.degrees(0.5 * tq_ / S2.THREAD_INERTIA * (n_ / 60.0) ** 2)
    print(f"THREAD TEST the test's torque on a free body (inertia {S2.THREAD_INERTIA:g}): {tq_ * 1000:.2f} mN m for {n_ / 60:.2f} s turned it {tot:.1f} deg; a true torque gives {want:.1f}", flush=True)
    # the torque is put on as a couple: two equal and opposite forces 10 mm either side of the cap's axis, every update
    from omni.physx import get_physx_simulation_interface
    from pxr import PhysicsSchemaTools, UsdUtils
    import carb
    sim = get_physx_simulation_interface()
    sid = UsdUtils.StageCache.Get().GetId(stage).ToLongInt()
    cid = PhysicsSchemaTools.sdfPathToInt(s["cap"])
    TQ = [0.0]

    capp = stage.GetPrimAtPath(s["cap"])
    fa = PhysxSchema.PhysxForceAPI.Apply(capp)       # a torque that acts in every physics step, about the world's z
    fa.CreateTorqueAttr(Gf.Vec3f(0.0, 0.0, 0.0))
    fa.CreateModeAttr("force")
    fa.CreateWorldFrameEnabledAttr(True)
    fa.CreateForceEnabledAttr(True)
    STEADY = bool(os.environ.get("THREAD_TEST_STEADY"))
    last = [None]

    def update():
        if STEADY:
            if last[0] != TQ[0]:
                fa.GetTorqueAttr().Set(Gf.Vec3f(0.0, 0.0, float(TQ[0])))
                last[0] = TQ[0]
            return app.update()
        if TQ[0]:
            w = ls.get_prim_world_pose(s["cap"])
            c, R = np.array(w[:3], float), ls.quat_to_matrix(w[3:7])
            F = TQ[0] / 0.020
            for sg in (1.0, -1.0):
                pos = c + R @ np.array([sg * 0.010, 0.0, 0.004])
                frc = R @ np.array([0.0, sg * F, 0.0])
                sim.apply_force_at_pos(sid, cid, carb.Float3(*[float(v) for v in frc]), carb.Float3(*[float(v) for v in pos]), "Force")
        app.update()

    def yaw():
        Rt = ls.quat_to_matrix(ls.get_prim_world_pose(s["tube"])[3:7])
        Rc = ls.quat_to_matrix(ls.get_prim_world_pose(s["cap"])[3:7])
        Rr = Rt.T @ Rc
        return math.degrees(math.atan2(Rr[1, 0], Rr[0, 0]))

    import os
    if os.environ.get("THREAD_TEST_FREE"):
        # is the test's own torque real? switch the thread off: the cap should then spin up under 1 mN m
        # (0.6 g cap, 13 mm across: about 1.3e-8 kg m2, so 1 mN m gives 7.7e4 rad/s2)
        print("THREAD TEST 0: thread switched off, 1 mN m for a quarter of a second", flush=True)
        s["joint"].GetJointEnabledAttr().Set(False)
        for _ in range(5):
            app.update()
        z0 = ls.get_prim_world_pose(s["cap"])[2]
        I_ = float(os.environ.get("THREAD_TEST_INERTIA", S2.THREAD_INERTIA))
        for tq_, n_ in ((0.001, 30), (0.0005, 30)):
            TQ[0] = 0.0
            for _ in range(240):            # let it come to rest first
                update()
            tot, last_ = 0.0, yaw()
            TQ[0] = tq_
            for _ in range(n_):
                update()
                y = yaw()
                tot += (y - last_ + 180.0) % 360.0 - 180.0
                last_ = y
            want = math.degrees(0.5 * tq_ / I_ * (n_ / 60.0) ** 2)
            print(f"THREAD TEST   free cap (inertia {I_:g}), {tq_ * 1000:.2f} mN m for {n_ / 60:.2f} s: turned {tot:.1f} deg; a true torque gives {want:.1f} (a little less with air drag and rubbing)", flush=True)
        TQ[0] = 0.0
        print(f"THREAD TEST   cap height changed {1000 * (ls.get_prim_world_pose(s['cap'])[2] - z0):.2f} mm", flush=True)
        return app.close()
    k = S2.THREAD_BREAK_NM / S2.THREAD_BREAK_DEG
    print(f"THREAD TEST spring {k:.4f} N m per degree; cap at {yaw():.2f} deg", flush=True)
    jp = s["joint"].GetPrim()
    print("THREAD TEST joint attributes:", {a_.GetName(): a_.Get() for a_ in jp.GetAttributes() if a_.Get() is not None and "xformOp" not in a_.GetName()}, flush=True)
    cp = stage.GetPrimAtPath(s["cap"])
    print("THREAD TEST cap attributes:", {a_.GetName(): a_.Get() for a_ in cp.GetAttributes() if "physics" in a_.GetName() or "physx" in a_.GetName()}, flush=True)
    TQ[0] = 0.06
    tr = []
    for i_ in range(60):
        update()
        tr.append(round(yaw(), 3))
    print("THREAD TEST 60 mN m switched on, cap angle at every update for 1 s:", tr, flush=True)
    TQ[0] = 0.0
    tr = []
    for i_ in range(30):
        update()
        tr.append(round(yaw(), 3))
    print("THREAD TEST switched off:", tr, flush=True)
    print("THREAD TEST 1: the bare spring (the thread model's slipping switched off)", flush=True)
    for tq in (0.01, 0.03, 0.06, 0.10, 0.0):
        TQ[0] = float(tq)
        for _ in range(120):
            update()
        print(f"THREAD TEST   torque {tq * 1000:5.0f} mN m -> cap at {yaw():7.2f} deg (by this test's own count a spring of the nominal size gives {tq / k:5.2f})", flush=True)
    print("THREAD TEST 2: the whole thread model", flush=True)
    for tq in (0.05, 0.10, 0.115, 0.125, 0.02, 0.035, 0.0):
        TQ[0] = float(tq)
        a0 = s["angle"]
        ev = []
        for _ in range(120):
            update()
            ev += [e["event"] for e in S2.update_threads()]
        print(f"THREAD TEST   torque {tq * 1000:5.0f} mN m for 2 s -> turned {s['angle'] - a0:8.2f} deg, now at {s['angle']:8.2f}, tight {s['tight']}, events {ev}", flush=True)
    app.close()


if __name__ == "__main__":
    main()
