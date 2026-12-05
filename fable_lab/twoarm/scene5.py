"""The two-arm cell-culture scene in the simulator: bench, incubator, flask, bottles, serological pipette in its wrapper,
pipette controller, snap-cap tube, and TWO reBot arms facing each other (layout5.py), each with a D405 on its wrist.

Importing this module starts the simulator (through scene 3's and scene 2's modules, whose arm, tube and helper code
is reused as it is). Call build(task) once. What moves by rule (door catch, latch, screw thread, wrapper, pipette
seat, liquids) is in mech.py; build() returns the Mech object that holds it.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
FL = HERE.parent
sys.path.insert(0, str(FL / "scene_v3" / "sim"))
sys.path.insert(0, str(HERE))
import scene3 as S3  # noqa: E402  (starts the simulator; reads --out)

import numpy as np  # noqa: E402
import layout5 as L5  # noqa: E402
import parts as PT  # noqa: E402

S2, L, L3, P, K, ls, app, args = S3.S2, S3.L, S3.L3, S3.P, S3.K, S3.ls, S3.app, S3.args
A = HERE / "assets"
MM = 0.001
TOP = L5.BENCH_TOP
WHITE, DARK, STEEL, BLUE, ORANGE, PINK, PAPER = (0.93, 0.93, 0.94), (0.10, 0.10, 0.12), (0.62, 0.64, 0.67), (0.13, 0.25, 0.62), (0.95, 0.45, 0.08), (0.90, 0.25, 0.40), (0.97, 0.96, 0.93)
CLEAR = (0.86, 0.90, 0.95)
TASKS = ("incubator", "uncap_flask", "tilt_flask", "attach_pipette", "pipette_transfer", "open_tube")


def stage():
    import isaacsim.core.experimental.utils.stage as stage_utils
    return stage_utils.get_current_stage()


def look(path, color, opacity=1.0, rough=0.4):
    """Give a prim (and what is under it) a plain surface of this colour; opacity below 1 makes it see-through."""
    from pxr import Gf, Sdf, UsdShade
    st = stage()
    name = "m_" + path.strip("/").replace("/", "_")
    mat = UsdShade.Material.Define(st, f"/World/Looks/{name}")
    sh = UsdShade.Shader.Define(st, f"/World/Looks/{name}/s")
    sh.CreateIdAttr("UsdPreviewSurface")
    sh.CreateInput("diffuseColor", Sdf.ValueTypeNames.Color3f).Set(Gf.Vec3f(*color))
    sh.CreateInput("roughness", Sdf.ValueTypeNames.Float).Set(float(rough))
    sh.CreateInput("opacity", Sdf.ValueTypeNames.Float).Set(float(opacity))
    mat.CreateSurfaceOutput().ConnectToSource(sh.ConnectableAPI(), "surface")
    UsdShade.MaterialBindingAPI.Apply(st.GetPrimAtPath(path)).Bind(mat, UsdShade.Tokens.strongerThanDescendants)


def part(path, name, pos, R=np.eye(3), color=WHITE, mass=None, opacity=1.0, collide=True, inertia=None):
    """A part from twoarm/assets at a full pose; with a mass it becomes a free body."""
    from pxr import Gf, UsdPhysics
    col = A / f"{name}_collision.obj"
    ls.load_mesh_prim(path, str(A / f"{name}.obj"), (0, 0, 0), color=color, material="plastic", collision=collide,
                      approximation="convexHull", collision_obj=str(col) if (collide and col.exists()) else None)
    ls.set_prim_world_pose(path, pos, ls.matrix_to_quat(R))
    if opacity < 1.0:                                              # (the visual mesh only: liquid drawn inside keeps its own colour)
        look(path + "/visual" if (collide and col.exists()) else path, color, opacity)
    if mass is not None:
        ls.make_rigid_body(path, mass, kinematic=False)
        if inertia is not None:
            UsdPhysics.MassAPI.Apply(stage().GetPrimAtPath(path)).CreateDiagonalInertiaAttr(Gf.Vec3f(inertia, inertia, inertia))
    return path


def extra(path, name, color):
    """A second visual mesh riding on a part (marks, coloured bits): no collision."""
    ls.load_mesh_prim(path, str(A / f"{name}.obj"), (0, 0, 0), color=color, material="plastic", collision=False)
    return path


def box(path, size, pos, color, collision=True):
    ls._box(path, size, pos, None, collision=collision)
    look(path, color)
    return path


def body_of_boxes(path, boxes, mass):
    """One free body made of boxes given in WORLD coordinates: [(name, size, centre, colour)]. The body's own frame is
    the world's at the start."""
    from pxr import UsdGeom
    UsdGeom.Xform.Define(stage(), path)
    for name, size, pos, color in boxes:
        box(f"{path}/{name}", size, pos, color)
    ls.make_rigid_body(path, mass, kinematic=False)
    return path


def quat_of(R):
    from pxr import Gf
    q = ls.matrix_to_quat(R)
    return Gf.Quatf(float(q[0]), Gf.Vec3f(float(q[1]), float(q[2]), float(q[3])))


def joint(kind, path, body0, body1, pos0, pos1, R0=np.eye(3), R1=np.eye(3), axis="Z", limits=None, break_force=None):
    """A joint between two bodies (body0 None: the world). pos/R: the joint's frame in each body's own frame."""
    from pxr import Gf, UsdPhysics
    cls = {"revolute": UsdPhysics.RevoluteJoint, "prismatic": UsdPhysics.PrismaticJoint, "fixed": UsdPhysics.FixedJoint}[kind]
    j = cls.Define(stage(), path)
    if body0:
        j.CreateBody0Rel().SetTargets([body0])
    j.CreateBody1Rel().SetTargets([body1])
    if kind != "fixed":
        j.CreateAxisAttr(axis)
        if limits:
            j.CreateLowerLimitAttr(float(limits[0]))
            j.CreateUpperLimitAttr(float(limits[1]))
    j.CreateLocalPos0Attr(Gf.Vec3f(*map(float, pos0)))
    j.CreateLocalPos1Attr(Gf.Vec3f(*map(float, pos1)))
    j.CreateLocalRot0Attr(quat_of(R0))
    j.CreateLocalRot1Attr(quat_of(R1))
    j.CreateJointEnabledAttr(True)
    if break_force is not None:
        j.CreateBreakForceAttr(float(break_force))
        j.CreateBreakTorqueAttr(float(break_force) * 0.05)
    return j


def drive(j, kind, stiffness=0.0, damping=0.0, max_force=None, target=0.0):
    from pxr import UsdPhysics
    d = UsdPhysics.DriveAPI.Apply(j.GetPrim(), kind)
    d.CreateTargetPositionAttr(float(target))
    d.CreateTargetVelocityAttr(0.0)
    d.CreateStiffnessAttr(float(stiffness))
    d.CreateDampingAttr(float(damping))
    if max_force is not None:
        d.CreateMaxForceAttr(float(max_force))
    return d


def no_contact(a, b):
    """Two things that pass through each other (their fit is kept by a joint or checked by rule instead)."""
    from pxr import Sdf, UsdPhysics
    UsdPhysics.FilteredPairsAPI.Apply(stage().GetPrimAtPath(a)).CreateFilteredPairsRel().AddTarget(Sdf.Path(b))


def frame_with_x(d):
    """A rotation whose x axis is d."""
    x = np.asarray(d, float) / np.linalg.norm(d)
    ref = np.array([0.0, 0.0, 1.0]) if abs(x[2]) < 0.9 else np.array([0.0, 1.0, 0.0])
    y = np.cross(ref, x)
    y /= np.linalg.norm(y)
    return np.stack([x, y, np.cross(x, y)], axis=1)


def clip(path, body0, body1, pos0, R0, pull, force, give=0.002):
    """A spring clip (or a paper seal) holding body1 to body0 (None: the world). pos0, R0: body1's pose in body0's frame
    now. It gives only along `pull` (a direction in body1's own frame), like a stiff spring that reaches `force` after
    `give` metres; mech.py lets go of it for good once it has been pulled that far. (The simulator's own breakable
    joints did not hold these light parts at all: first test, 2026-11-25.)"""
    Rj = frame_with_x(pull)
    j = joint("prismatic", path, body0, body1, pos0, (0, 0, 0), R0=np.asarray(R0) @ Rj, R1=Rj, axis="X", limits=(-0.0003, 0.05))
    drive(j, "linear", stiffness=force / give, damping=force / give * 0.02)
    return j


# ------------------------------------------------------------------------------------------------ the room and bench
def build_room():
    from isaacsim.core.experimental.objects import DomeLight
    ls.define_physics_scene(steps_per_second=S2.PHYSICS_HZ, gpu=True)
    box("/World/Floor", (6.0, 6.0, 0.1), (0, 0, -0.05), (0.45, 0.45, 0.47))
    box("/World/WallN", (6.0, 0.1, 3.0), (0, 2.2, 1.5), (0.80, 0.80, 0.82))
    DomeLight("/World/DomeLight").set_intensities(650)
    box("/World/Bench/Stand", (L5.BENCH_LEN, L5.BENCH_DEPTH, TOP - 0.04), (0, L5.BENCH_DEPTH / 2, (TOP - 0.04) / 2), (0.5, 0.5, 0.52))
    box("/World/Bench/Top", (L5.BENCH_LEN, L5.BENCH_DEPTH, 0.04), (0, L5.BENCH_DEPTH / 2, TOP - 0.02), (0.78, 0.78, 0.80))


# ------------------------------------------------------------------------------------------------ the incubator
def build_incubator(M, shift=(0.0, 0.0)):
    """shift: where this episode's incubator stands, from layout5's place (x, y in metres)."""
    import mech
    I = L5.INC
    x0, x1, fy, dep, H, w = I["x0"] + shift[0], I["x1"] + shift[0], I["front_y"] + shift[1], I["depth"], I["height"], I["wall"]
    cx, wid = (x0 + x1) / 2, x1 - x0
    by = fy + dep
    z0 = TOP
    door_h = H - 0.07                                             # the top strip carries the display
    for name, size, pos in (("Bottom", (wid, dep, w), (cx, fy + dep / 2, z0 + w / 2)), ("Top", (wid, dep, w), (cx, fy + dep / 2, z0 + H - w / 2)),
                            ("Left", (w, dep, H), (x0 + w / 2, fy + dep / 2, z0 + H / 2)), ("Right", (w, dep, H), (x1 - w / 2, fy + dep / 2, z0 + H / 2)),
                            ("Back", (wid, w, H), (cx, by - w / 2, z0 + H / 2)), ("Strip", (wid, 0.03, H - door_h - 0.002), (cx, fy - 0.015, z0 + door_h + 0.002 + (H - door_h - 0.002) / 2))):
        box(f"/World/Inc/{name}", size, pos, WHITE)
    box("/World/Inc/Display", (0.07, 0.004, 0.045), (x0 + 0.06, fy - 0.032, z0 + door_h + (H - door_h) / 2), DARK, collision=False)
    box("/World/Inc/DisplayGlow", (0.05, 0.002, 0.012), (x0 + 0.06, fy - 0.035, z0 + door_h + (H - door_h) / 2 + 0.008), (0.3, 0.75, 0.95), collision=False)
    for k, sz in enumerate(I["shelf_z"]):
        box(f"/World/Inc/Shelf{k}", (wid - 2 * w - 0.004, dep - w - 0.07, 0.004), (cx, fy + 0.06 + (dep - w - 0.07) / 2, z0 + sz), STEEL)
        for i, dx in enumerate((-0.07, 0.03)):                       # flasks on the shelves, for looks (fixed, no contact)
            p = np.array([cx + dx, fy + 0.10, z0 + sz + 0.003])
            Rz = np.array([[0, -1.0, 0], [1.0, 0, 0], [0, 0, 1.0]]) @ np.diag([-1.0, -1.0, 1.0])       # neck toward the door
            f = part(f"/World/Inc/Flask{k}{i}", "flask", p + np.array([0, 0.09, 0]), Rz, CLEAR, opacity=0.35, collide=False)
            b, d = PT.neck_axis()
            Rc = Rz @ PT._rot_y(90 - PT.FLASK["neck_up_deg"])[:3, :3]
            part(f"/World/Inc/FlaskCap{k}{i}", "flask_cap", p + np.array([0, 0.09, 0]) + Rz @ (b + d * (PT.FLASK["neck_len"] - PT.CAP["on_neck"])), Rc, ORANGE, collide=False)
    # outer door: a slab with a vertical bar handle near its left edge, hinged at its right edge
    fd = fy - I["door_gap"]                                       # the door's back face stands this far off the housing's front
    hx = x0 + I["handle_from_left"]
    hz0, hz1 = I["handle_z"]
    so, bar = I["handle_standoff"], I["handle_bar"]
    door = body_of_boxes("/World/Inc/Door", [
        ("slab", (wid, I["door_t"], door_h - 0.012), (cx, fd - I["door_t"] / 2, z0 + 0.006 + (door_h - 0.012) / 2), WHITE),
        ("foot0", (bar, so, 0.018), (hx, fd - I["door_t"] - so / 2, z0 + hz0 + 0.012), DARK),
        ("foot1", (bar, so, 0.018), (hx, fd - I["door_t"] - so / 2, z0 + hz1 - 0.012), DARK)], 1.6)
    # the handle's bar is ROUND, so that a gripper closed loosely round it can turn on it as the door swings
    ls.load_mesh_prim(door + "/bar", str(A / "handle_bar.obj"), (hx, fd - I["door_t"] - so, z0 + (hz0 + hz1) / 2), color=DARK, material="plastic",
                      approximation="convexHull", collision_obj=str(A / "handle_bar_collision.obj"))
    ls.make_rigid_body(door, 1.6, kinematic=False)                   # (again: so that the bar's collider gets the body's settings)
    hinge = (x1, fd, z0 + door_h / 2)
    jd = joint("revolute", "/World/Inc/DoorHinge", None, door, hinge, hinge, limits=(0.0, I["door_max_deg"]))
    dd = drive(jd, "angular", stiffness=L5.DOOR_CATCH_NM / L5.DOOR_CATCH_DEG, damping=0.002)
    # inner glass door, set back in the opening, hinged at its right edge, with the latch knob near its left edge
    gy = fy + I["glass_inset"]
    gx0, gx1, gz0, gz1 = x0 + w + 0.002, x1 - w - 0.002, z0 + w + 0.002, z0 + door_h - 0.004
    glass = body_of_boxes("/World/Inc/Glass", [("pane", (gx1 - gx0, I["glass_t"], gz1 - gz0), ((gx0 + gx1) / 2, gy + I["glass_t"] / 2, (gz0 + gz1) / 2), CLEAR)], 0.9)
    look("/World/Inc/Glass/pane", (0.80, 0.90, 0.95), 0.22, rough=0.05)
    ghinge = (gx1, gy, (gz0 + gz1) / 2)
    jg = joint("revolute", "/World/Inc/GlassHinge", None, glass, ghinge, ghinge, limits=(0.0, 120.0))
    dg = drive(jg, "angular", stiffness=2.0, damping=0.002)         # held shut by the latch (2 N m per degree) until the knob is turned
    kx, kz = gx0 + I["knob_from_left"], z0 + I["knob_z"]
    wl, wt = I["knob_wing"]
    knob = body_of_boxes("/World/Inc/Knob", [("shaft", (0.016, I["knob_len"], 0.016), (kx, gy - I["knob_len"] / 2, kz), DARK),
                                               ("wing", (wt, 0.014, wl), (kx, gy - I["knob_len"] + 0.007, kz), DARK)], 0.03)
    kp = (kx, gy, kz)
    Ry = np.array([[1.0, 0, 0], [0, 0, -1.0], [0, 1.0, 0]])         # the joint's Z along the world's -y (out of the door, toward the user)
    jk = joint("revolute", "/World/Inc/KnobAxle", glass, knob, kp, kp, R0=Ry, R1=Ry, limits=(-2.0, 92.0))
    dk = drive(jk, "angular", stiffness=L5.KNOB_FRICTION_NM / mech.KNOB_GIVE_DEG, damping=L5.KNOB_FRICTION_NM / mech.KNOB_GIVE_DEG * 0.02)   # friction: see mech.Mech._friction
    no_contact(knob, glass)
    M.add_incubator(door, jd, dd, glass, jg, dg, knob, jk, dk, hinge, ghinge, kp)


# ------------------------------------------------------------------------------------------------ flask, bottles
def flask_pose(xy, yaw_deg=0.0):
    """The flask lying on the bench with its middle at xy, neck toward +x turned by yaw."""
    a = math.radians(yaw_deg)
    R = np.array([[math.cos(a), -math.sin(a), 0], [math.sin(a), math.cos(a), 0], [0, 0, 1.0]])
    mid = np.array([(PT.FLASK["body_len"] + PT.FLASK["shoulder_len"]) / 2, 0.0, 0.0])
    return np.array([xy[0], xy[1], TOP + 0.0005]) - R @ mid, R


def build_flask(M, xy, yaw_deg=0.0, capped=True, medium_ml=None):
    pos, R = flask_pose(xy, yaw_deg)
    F, C = PT.FLASK, PT.CAP
    ml = F["medium_ml"] if medium_ml is None else medium_ml
    flask = part("/World/Flask", "flask", pos, R, CLEAR, mass=F["mass"] + ml * 0.001, opacity=0.30, inertia=S2.THREAD_INERTIA)
    b, d = PT.neck_axis()
    Rn = PT._rot_y(90 - F["neck_up_deg"])[:3, :3]                   # the cap's frame in the flask's: +z along the neck
    seat = b + d * (F["neck_len"] - C["on_neck"])                   # where the cap's open end sits when screwed home
    cap_pos, cap_R = pos + R @ seat, R @ Rn
    if not capped:                                                   # the cap lies on the bench beside the flask, open end down
        cap_pos, cap_R = np.array([xy[0] + 0.02, xy[1] - 0.075, TOP + 0.0005 + C["len"]]), np.diag([1.0, -1.0, -1.0])
    cap = part("/World/FlaskCap", "flask_cap", cap_pos, cap_R, ORANGE, mass=C["mass"], inertia=S2.THREAD_INERTIA)
    extra(cap + "/mark", "flask_cap_mark", DARK)
    no_contact(cap, flask)
    jt = None
    if capped:
        jt = joint("revolute", "/World/FlaskThread", flask, cap, seat, (0, 0, 0), R0=Rn)
        dt = drive(jt, "angular", stiffness=S2.THREAD_BREAK_NM / S2.THREAD_BREAK_DEG * S2.THREAD_K_CAL, damping=S2.THREAD_BREAK_NM / S2.THREAD_BREAK_DEG * 0.02)
    M.add_flask(flask, cap, jt, Rn, seat, ml)
    return flask, cap


def build_bottle(M, name, xy, ml):
    import liquids
    B = PT.BOTTLE
    path = part(f"/World/{name}", "bottle", (xy[0], xy[1], TOP + 0.0005), np.eye(3), CLEAR, mass=B["mass"] + ml * 0.001, opacity=0.30)
    prof = liquids.Profile(PT.bottle_profile())
    M.add_container(name, path, prof, liquids.LiquidBody(path, prof, ml * 1000.0, PINK))
    return path


# ------------------------------------------------------------------------------------------------ pipette, wrapper, controller
def build_pipette(M, pos, R, wrapped=True, in_rack=True):
    import liquids
    import mech
    S, W = PT.PIPETTE, PT.WRAP
    pip = part("/World/Pipette", "pipette", pos, R, CLEAR, mass=S["mass"], opacity=0.35)
    extra(pip + "/rings", "pipette_rings", DARK)
    extra(pip + "/band", "pipette_band", ORANGE)
    prof = liquids.Profile(PT.pipette_profile())
    liquid = liquids.LiquidBody(pip, prof, 0.0, PINK)
    sleeve = end = js = je = jc = None
    if wrapped:
        sleeve = part("/World/WrapSleeve", "wrap_sleeve", pos, R, PAPER, mass=W["mass_sleeve"])
        end = part("/World/WrapEnd", "wrap_end", pos, R, PAPER, mass=W["mass_end"])
        for a, b in ((sleeve, pip), (end, pip), (end, sleeve)):
            no_contact(a, b)
        js = joint("prismatic", "/World/WrapSlide", pip, sleeve, (0, 0, 0), (0, 0, 0), axis="Z")
        ds = drive(js, "linear", stiffness=L5.WRAP_SLIDE_N / mech.SLIDE_GIVE, damping=5.0)     # friction: see mech.Mech._friction
        je = clip("/World/WrapSeal", sleeve, end, (0, 0, 0), np.eye(3), (0, 0, 1.0), L5.WRAP_END_N)     # tears off along the pipette, away from it
        if in_rack:                                                   # the rack's spring clip holds the wrapped pipette by its sleeve;
            jc = clip("/World/RackClip", None, sleeve, pos, R, R.T @ np.array([0.0, -1.0, 0.0]), L5.CLIP_N)   # it lets go toward the bench's front (-y)
    M.add_pipette(pip, prof, liquid, sleeve, end, js, je, jc, ds if wrapped else None)
    return pip


def build_rack(pos, R):
    """The rack, for looks: a foot under the tip end and a post beside the pipette up to its clip (the clip itself is the
    joint that holds the sleeve; nothing of the rack is in the pipette's way)."""
    z = R[:, 2]
    box("/World/Rack/Foot", (0.05, 0.07, 0.012), (pos[0] - 0.01, pos[1], TOP + 0.006), STEEL, collision=False)
    p = pos + z * 0.10
    box("/World/Rack/Post", (0.008, 0.008, p[2] - TOP), (p[0], p[1] + 0.022, TOP + (p[2] - TOP) / 2), STEEL, collision=False)
    box("/World/Rack/Clip", (0.02, 0.016, 0.006), (p[0], p[1] + 0.012, p[2]), DARK, collision=False)


def controller_dock_pose(arm="R", out_deg=L5.DOCK_AT[0], dist=L5.DOCK_AT[1], handle_h=L5.DOCK_HANDLE_H, nose_tilt_deg=30.0):
    """Pose of the controller in its clip stand, as a hand would hold it: nose pointing down and away from the arm
    (nose_tilt_deg from straight down), handle hanging below the head on the arm's side. out_deg: the direction from
    the arm's axis to the stand, as an angle in the world (from +x toward +y); dist: the handle's middle from that
    axis; handle_h: its height above the bench. With a 320 mm pipette on, the tip is then about 55 mm above the bench.
    Returns (position of the nose's opening, R with the controller's axes as columns)."""
    a = L5.ARMS[arm]
    out = np.array([math.cos(math.radians(out_deg)), math.sin(math.radians(out_deg)), 0.0])
    t = math.radians(nose_tilt_deg)
    z = out * math.sin(t) - np.array([0, 0, 1.0]) * math.cos(t)       # the nose's direction
    x = -out * math.cos(t) - np.array([0, 0, 1.0]) * math.sin(t)      # the controller's back: toward the arm, and down
    R = np.stack([x, np.cross(z, x), z], axis=1)
    Hf = np.load(A / "controller_handle_frame.npy")
    hand = np.array([a["xy"][0], a["xy"][1], TOP + handle_h]) + out * dist
    return hand - R @ Hf[:3, 3], R


def build_controller(M, pos, R, pipette_on=False):
    C = PT.CTRL
    ctrl = part("/World/Controller", "controller", pos, R, WHITE, mass=C["mass"])
    extra(ctrl + "/blue", "controller_blue", BLUE)
    back = R[:, 0] * np.array([1.0, 1.0, 0.0])                    # the stand lets go when the controller is pulled level, back toward the arm
    jc = clip("/World/DockClip", None, ctrl, pos, R, R.T @ (back / np.linalg.norm(back)), L5.CLIP_N + 4.0)
    # the stand, for looks: a post behind the head
    back = pos - R[:, 2] * (C["nose_len"] + C["head_len"] + 0.02)
    box("/World/Dock/Post", (0.02, 0.02, back[2] - TOP), (back[0], back[1], TOP + (back[2] - TOP) / 2), STEEL, collision=False)
    M.add_controller(ctrl, jc, pipette_on)
    return ctrl


# ------------------------------------------------------------------------------------------------ snap-cap tube
def build_tube(M, xy, lid_open=False):
    L.STAND_ORIGIN = np.array([xy[0], xy[1], TOP])
    S2.place("/World/Stand", "stand.obj", L.STAND_ORIGIN, color=S2.STEEL)
    top = L.stand_nest(0)
    seat = top - np.array([0, 0, P.TUBE_LENGTH * MM])
    path = S2.tube("/World/Tubes/snap", seat + np.array([0, 0, 0.002]), S2.rot_z(0.0), free=True, lid_open_deg=S2.HINGE_REST_DEG if lid_open else 0.0)
    M.add_tube(path, seat)
    return path


# ------------------------------------------------------------------------------------------------ the two arms
def add_arm(name, out_dir):
    """Import one reBot arm at layout5's place for it (scene 3's own arm description, moved), with servos, and return
    (articulation root path, {link name: path})."""
    from isaacsim.core.utils.extensions import enable_extension
    from isaacsim.core.utils.stage import add_reference_to_stage
    from pxr import PhysxSchema, Usd, UsdPhysics

    a = L5.ARMS[name]
    keep = (L3.ARM_XY, L3.ARM_YAW)
    L3.ARM_XY, L3.ARM_YAW = a["xy"], a["yaw"]
    try:
        urdf = S3.make_urdf(out_dir)
    finally:
        L3.ARM_XY, L3.ARM_YAW = keep
    enable_extension("isaacsim.asset.importer.urdf")
    from isaacsim.asset.importer.urdf import URDFImporter, URDFImporterConfig
    usd = URDFImporter(URDFImporterConfig(urdf_path=str(urdf), usd_path=str(out_dir / "usd"), fix_base=True, collision_type="Convex Hull")).import_urdf()
    prim_path = f"/World/Robot{name}"
    add_reference_to_stage(usd_path=usd, prim_path=prim_path)
    root, links = None, {}
    for prim in Usd.PrimRange(stage().GetPrimAtPath(prim_path)):
        if root is None and prim.HasAPI(UsdPhysics.ArticulationRootAPI):
            root = str(prim.GetPath())
        n = prim.GetName()
        if prim.IsA(UsdPhysics.RevoluteJoint) and n in S3.ARM_JOINTS:
            d = UsdPhysics.DriveAPI.Apply(prim, "angular")
            d.CreateStiffnessAttr(S3.ARM_K)
            d.CreateDampingAttr(S3.ARM_C)
            d.CreateMaxForceAttr(float(K.EFFORT[S3.ARM_JOINTS.index(n)]))
        if prim.IsA(UsdPhysics.PrismaticJoint) and n in S3.FINGER_JOINTS:
            d = UsdPhysics.DriveAPI.Apply(prim, "linear")
            d.CreateStiffnessAttr(S3.FINGER_K)
            d.CreateDampingAttr(S3.FINGER_C)
            d.CreateMaxForceAttr(L3.FINGER_FORCE)
        if prim.HasAPI(UsdPhysics.RigidBodyAPI):
            PhysxSchema.PhysxRigidBodyAPI.Apply(prim).CreateDisableGravityAttr(True)
            links[n] = str(prim.GetPath())
    print(f"arm {name}: root {root}, {len(links)} links", flush=True)
    return root, links


def build(task, rng=None, arms=True, seed=None):
    """Everything. Returns (Mech, {arm: (root, links, wrist camera, camera-in-gripper pose)}).
    The ONLY cameras in the scene are the two wrist cameras (the user, 2026-11-25: there is no third-person camera)."""
    import mech
    rng = rng or np.random.default_rng(0)
    j = lambda s: float(rng.uniform(-s, s))                           # this episode's own small shifts
    M = mech.Mech(ls, S2, L5, PT, task)
    build_room()
    # The incubator's own shift comes from a separate draw, so that the other things stand where they did for a seed
    # before it was added. Seed 11 (the first day's episodes, made before that) keeps layout5's place.
    ish = np.random.default_rng(1000 + (seed or 0)).uniform(-0.015, 0.015, 2) if seed not in (None, 11) else (0.0, 0.0)
    build_incubator(M, (float(ish[0]), float(ish[1])))
    line = L5.LINE_Y
    parked = task not in ("uncap_flask", "tilt_flask")
    fxy = L5.PARK["flask"] if parked else L5.FLASK_XY
    build_flask(M, (fxy[0] + j(0.015), fxy[1] + j(0.012)), yaw_deg=j(6.0), capped=(task != "tilt_flask"))
    for name, at, ml in (("MediaBottle", L5.BOTTLE_AT, PT.BOTTLE["medium_ml"]), ("Vessel", L5.VESSEL_AT, 0.0)):
        x, y = L5.at("R", *at)
        build_bottle(M, name, (x + j(0.012), y + j(0.012)), ml)
    wrapped = task not in ("tilt_flask", "pipette_transfer")
    dock_pos, dock_R = controller_dock_pose()
    if wrapped:
        rp, rR = L5.rack_pose()
        if task != "attach_pipette":                                 # parked: the rack stands at the front of the bench
            rp = rp + np.array([0.0, L5.PARK["rack_dy"], 0.0])
        rp = rp + np.array([j(0.008), j(0.008), 0.0])
        build_rack(rp, rR)
        build_pipette(M, rp, rR, wrapped=True)
        build_controller(M, dock_pos, dock_R, pipette_on=False)
    else:                                                             # the pipette is already on the controller, in the dock
        seat = sum(L5.NOSE_SEAT) / 2
        build_controller(M, dock_pos, dock_R, pipette_on=True)
        Rp = dock_R @ np.diag([1.0, -1.0, -1.0])                     # the pipette's +z (tip to mouthpiece) is the nose's -z
        build_pipette(M, dock_pos + dock_R[:, 2] * (PT.PIPETTE["len"] - seat), Rp, wrapped=False)
    txy = L5.TUBE_STAND_XY if task == "open_tube" else L5.PARK["tube"]
    build_tube(M, (txy[0] + j(0.012), txy[1] + j(0.012)))
    robots = {}
    if arms:
        for name in ("L", "R"):
            root, links = add_arm(name, S2.REPO.parent / "data" / "twoarm" / "robot" / name)
            wrist, C = S3.add_wrist_camera(links)
            wrist.add_distance_to_image_plane_to_frame()
            robots[name] = (root, links, wrist, C)
    M.finish()
    return M, robots
