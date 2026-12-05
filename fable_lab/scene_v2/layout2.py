"""Where everything stands in scene 2 (metres). One definition for the reach check, the previews and the simulator.

World frame: origin on the floor under the middle of the bench's front edge; x along the bench, y from the robot's
side into the bench, z up.
"""
from __future__ import annotations

import math
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent / "cad"))
import params as P  # noqa: E402

MM = 0.001
BENCH_TOP = 0.90
BENCH_LEN, BENCH_DEPTH = 1.60, 0.75

# ---- bench items: position of each part's own origin (see cad/build.py for the part frames)
CF_ORIGIN = np.array([-0.70, 0.10, BENCH_TOP])                 # centrifuge: front-left-bottom corner, front faces the robot
RACK_ORIGIN = np.array([-0.17, 0.20, BENCH_TOP])               # rack: centre of the grid, on the bench
STAND_ORIGIN = np.array([0.02, 0.15, BENCH_TOP])               # two single-tube work nests
TIP_RACK_XY, WASTE_BIN_XY, TRAY_XY, TOOL_DOCK_XY = (0.20, 0.27), (0.37, 0.27), (0.20, 0.10), (0.62, 0.30)

# ---- robot: rail beside the bench, one lifting column, two arms
RAIL_Y = -0.32                  # column axis in front of the bench edge
RAIL_X = (-0.95, 0.75)          # carriage travel
LIFT_Z = (0.95, 1.65)           # height of the arms' mounting faces above the floor
ARM_DX = 0.15                   # each arm's mounting face is this far to the side of the column axis
DEFAULT_MOUNT = "side"          # arms on the two sides of the column like shoulders, pointing away from each other


def column_back(mount):
    """How far the column stands behind the arms' mounting points: under the shoulders for the side mount."""
    return 0.0 if mount == "side" else 0.14
TOOL_LEN = 0.2175               # flange to gripping point: changer 0.030 + gripper body 0.095 + finger 0.095, less half the 5 mm pad
TOOL_BODY_LEN, TOOL_BODY_R, FINGER_R = 0.125, 0.036, 0.008

# ---- one camera on each wrist, fixed to the tool (tool frame: z from the flange toward the tool's working point,
# y the gripper's closing direction). Modelled on a short-range depth camera of the RealSense D405 class used as a
# plain colour camera: 87 degrees wide, 1280 x 720, 42 x 42 x 23 mm.
CAM_EYE = (0.065, 0.0, 0.095)             # beside the lower end of the tool body, on the side the fingers do not close along
CAM_TARGET = (0.0, 0.0, TOOL_LEN)         # looks at the tool's working point
CAM_RIGHT = (0.0, 1.0, 0.0)               # image right = closing direction: the two fingers appear left and right
CAM_RES = (1280, 720)
CAM_HFOV_DEG = 87.0
CAM_FOCAL_MM = 20.955 / 2 / math.tan(math.radians(CAM_HFOV_DEG / 2))     # for the simulator's 20.955 mm wide film
CAM_FOCAL_PX = CAM_RES[0] / 2 / math.tan(math.radians(CAM_HFOV_DEG / 2))
ROTOR_YAW_DEG = 180.0 / 24                # how the rotor happens to be turned (it spins freely)
# ---- LEAP Hand on a wrist: LAB_HANDS=leap_L puts one on the left arm (the right keeps its gripper), LAB_HANDS=leap on both.
# The hand is mounted palm-down on the flange: palm frame x (the way the straight fingers point) = tool x, palm face
# normal = tool z (out from the wrist), so the fingers curl toward the work and the thumb and index tips meet in
# front of the palm. The palm's origin is placed so that this pinch point lies on the tool axis.
HAND_PINCH_PALM = (-0.020, 0.010, -0.130)        # thumb-index pinch point in the palm's frame (hand_kin.find_pinch)
HAND_PINCH_Q = {"index": (1.06, -0.035, 0.624, 0.738), "thumb": (1.053, 0.618, 0.669, 0.297)}
HAND_ADAPTER_H = TOOL_LEN - 0.030 - 0.0113 - 0.130   # spacer between the tool changer and the palm's back: makes the pinch point
                                                 # as far from the flange as the gripper's gripping point (46 mm)
HAND_PALM_BACK = 0.0113                          # the palm's flat back is this far above its origin
HAND_ORIGIN = (0.020, 0.010, 0.030 + HAND_ADAPTER_H + HAND_PALM_BACK)       # palm origin in the tool frame (0.030 = changer)
HAND_TOOL_LEN = HAND_ORIGIN[2] + 0.130           # flange to the pinch point, along the tool axis
HAND_R = ((1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0))              # palm axes x, y, z as ROWS -> tool = R^T... see palm_in_tool()
HAND_CAM_EYE = (-0.020, -0.040, 0.118)           # the hand's camera: on the palm's edge between thumb and index, level with the
                                                 # palm's face, looking out at the pinch point (seen between the two fingertips)
HAND_CAM_RIGHT = (1.0, 0.0, 0.0)


HAND_ARMS = {"leap": ("R", "L"), "leap_L": ("L",), "xela_L": ("L",)}.get(os.environ.get("LAB_HANDS", ""), ())
HAND_MODEL = "xela" if os.environ.get("LAB_HANDS", "").startswith("xela") else "leap"      # which hand: robot/hand_kin.py or robot/hand_xela.py
HAND_PINCH_AXIS = (1.0, 0.0, 0.0)                # from the thumb's tip centre to the index's, in the palm's frame
HAND_TIP_R = 0.010                               # a fingertip's surface is about this far from its 'tip centre'
HAND_READY_GAP = 0.045                           # 'ready' shape: distance between the thumb's and the index's tip centres
HAND_MIN_GAP = 0.012                             # a grip by touch gives up at this distance between tip centres
if HAND_MODEL == "xela":
    # LeapXELA (hand_xela.py; its palm frame: straight fingers along +z, palm face toward -y, index on the +x side).
    # Mounted palm-down: palm -y = tool z, palm z = tool x, palm x = -tool y. Thumb and index hang straight down from
    # the palm and meet 93 mm below its face; that pinch point is on the tool axis, as far from the flange as the
    # gripper's gripping point. Pose found by sampling (pads facing each other, most joint room for gaps 32-80 mm).
    HAND_PINCH_PALM = (0.045, -0.125, 0.115)
    HAND_PINCH_AXIS = (0.0, 0.0, 1.0)
    HAND_PINCH_Q = {"index": (0.83, 0.187, 1.337, -0.184), "thumb": (1.577, 0.065, 0.932, -0.896)}
    HAND_ORIGIN = (-0.115, 0.045, TOOL_LEN - 0.125)      # palm origin in the tool frame; the palm's back is then 61 mm from the flange
    HAND_TOOL_LEN = TOOL_LEN
    HAND_TIP_R = 0.0153
    HAND_READY_GAP = 0.062
    HAND_MIN_GAP = 0.020                         # commanded; the fingertips themselves are never driven into each other (see the server)
    HAND_CAM_EYE = (0.0, -0.075, 0.150)          # beside the palm on the index's side, looking at the pinch point from across the pinch line
    HAND_CAM_RIGHT = (1.0, 0.0, 0.0)             # image right = toward the index


def has_hand(arm):
    """Does this arm ("R"/"L", or side +1/-1) carry a hand?"""
    if not isinstance(arm, str):
        arm = "R" if arm > 0 else "L"
    return arm[0] in HAND_ARMS


def palm_in_tool():
    """4x4 pose of the palm frame in the tool frame (tool z out from the wrist)."""
    T = np.eye(4)
    if HAND_MODEL == "xela":
        T[:3, 0], T[:3, 1], T[:3, 2] = (0.0, -1.0, 0.0), (0.0, 0.0, -1.0), (1.0, 0.0, 0.0)
    else:
        T[:3, 0], T[:3, 1], T[:3, 2] = (1.0, 0.0, 0.0), (0.0, -1.0, 0.0), (0.0, 0.0, -1.0)
    T[:3, 3] = HAND_ORIGIN
    return T


# lid tool (left arm), in the tool frame: the suction cup is on the tool axis at TOOL_LEN. The hook hangs on a
# thin stem that is offset HOOK_Y along +y from the tool axis for its last HOOK_STEM (an arm joins it to the
# tool), reaches 10 mm further than the cup, and ends in a lip pointing along +y. The offset keeps the lid
# tool's body 12 cm away from a gripper that holds the tube from above.
HOOK_Y = 0.120
HOOK_STEM = 0.060
HOOK_END_Z = TOOL_LEN + 0.010             # far end of the hook
HOOK_LIP = (0.0015, 0.0075, 0.0015)       # the lip spans y from .. to .. beyond the stem's axis, and is this thick
HOOK_POINT = (0.0, HOOK_Y + 0.0045, HOOK_END_Z - 0.0015)    # middle of the lip's upper face (the face that lifts a tab)
# cap driver on the same tool, for SCREW caps (design; in the robot model only when LAB_CAP_DRIVER=1): a small geared
# motor with unlimited rotation turning a splined socket that drops over the cap. It hangs on the side opposite the
# hook, parallel to the tool axis, and its mouth reaches 12 mm further than the suction cup (2 mm further than the
# hook), so that with the socket down over a cap nothing else on the tool is lower near that tube.
CAP_Y = -0.070                            # socket axis, from the tool axis
CAP_MOUTH_Z = TOOL_LEN + 0.012            # open end of the socket
CAP_SOCKET = {"od": 0.017, "bore": 0.0134, "depth": 0.008, "length": 0.014}     # for a 13 mm ribbed cap, 8 mm of it inside
CAP_FLOAT = 0.005                         # spring travel along the axis: the cap rises on its thread as it turns
CAP_MOTOR = (0.020, 0.034, 0.026)         # Dynamixel XL330 class (stated size 20 x 34 x 26 mm, 18 g), output axis along tool z
CAP_POINT = (0.0, CAP_Y, CAP_MOUTH_Z)     # centre of the socket's mouth
# pipette channel on the same tool: a slim shaft parallel to the tool axis, on the side away from the wrist camera.
# A tip is pushed onto the nozzle's cone and held by friction; an ejector fork slides down the shaft to push it off.
PIP_X = -0.034                            # shaft axis, from the tool axis
NOZZLE_END_Z = TOOL_LEN + 0.005           # the bare nozzle reaches 5 mm further than the suction cup and 5 mm LESS than the
                                          # hook: at 20 mm further it pressed on the rack's tubes while the hook worked at a
                                          # tube (runs pip5, pip9), lifting the whole tool 3 mm so the hook missed the tab
NOZZLE_R = 0.0033                         # nozzle cone at its end (the tip's collar bore is 3.5 mm in radius)
NOZZLE_SEAL_DEPTH = (0.004, 0.009)        # nozzle this far inside a tip's collar = the tip is on
EJECT_STROKE = 0.008                      # travel of the ejector fork
TIP_LENGTH, TIP_COLLAR_Z = 0.060, 0.052   # the pipette tips of the existing bench (simulation/assets/cad/pipette_tip.obj)
NOZZLE_POINT = (PIP_X, 0.0, NOZZLE_END_Z)                   # end of the bare nozzle
TIP_END_POINT = (PIP_X, 0.0, NOZZLE_END_Z - 0.0048 + TIP_LENGTH)   # end of a tip that is on (nozzle 4.8 mm inside its collar)


def _sc():
    a = math.radians(P.ROTOR_ANGLE)
    return math.sin(a), math.cos(a)


ROTOR_ORIGIN = CF_ORIGIN + np.array([P.CF_W / 2, P.CF_BOWL_CENTER_Y, P.CF_DECK_H - P.ROTOR_TOP_BELOW_DECK]) * MM
DECK_Z = BENCH_TOP + P.CF_DECK_H * MM


def rotor_bore(i):
    """Bore i in the world: (mouth point on the rotor's conical face, unit axis out of the bore, unit vector across
    the bore in the radial plane pointing toward the hub and down)."""
    s, c = _sc()
    depth = P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE
    r_e = P.ROTOR_MAX_R - depth * s
    z_e = -P.ROTOR_FACE_HALF * s
    a = 2 * math.pi * i / P.ROTOR_N + math.radians(ROTOR_YAW_DEG)
    e = ROTOR_ORIGIN + np.array([r_e * math.cos(a), r_e * math.sin(a), z_e]) * MM
    return e, np.array([-s * math.cos(a), -s * math.sin(a), c]), np.array([-c * math.cos(a), -c * math.sin(a), -s])


def rack_slot(r, c):
    """World position of the rim-top centre of a tube seated in rack place (row r, column c)."""
    x = (c - (P.RACK_N - 1) / 2) * P.RACK_PITCH
    y = (r - (P.RACK_N - 1) / 2) * P.RACK_PITCH
    return RACK_ORIGIN + np.array([x, y, P.RACK_HEIGHT + P.RACK_TUBE_ABOVE]) * MM


def stand_nest(k):
    """World position of the rim-top centre of a tube seated in work-stand nest k (0 or 1)."""
    return STAND_ORIGIN + np.array([(k - 0.5) * P.STAND_PITCH, 0.0, P.STAND_SIZE[2] + P.STAND_TUBE_ABOVE]) * MM


# hand-held pipette (shape after a single-channel air-displacement pipette; plunger and tip ejector are driven
# electrically, as on an electronic pipette). Its own frame: origin at the nozzle's end, +z up its axis.
PIPETTE = dict(nozzle_r=0.0033, nozzle_len=0.012, shaft_r=0.0045, shaft_top=0.090, body_r=0.009, body_top=0.190,
               flange_r=0.014, flange_top=0.198, knob_r=0.007, top=0.215, mass=0.08)
PIP_STAND_XY = (0.50, 0.34)      # the stand's post; the pipette hangs 9 cm in front of it (toward the robot)
PIP_HANG = (0.50, 0.25, BENCH_TOP + 0.075)   # nozzle end of the hanging pipette
TIP_RACK_H, TIP_PITCH, N_TIPS = 0.055, 0.009, 10        # the existing bench's tip rack; row A (10 tips) is stocked


def tip_slot(k):
    """World position of the collar top of tip k (0..9) standing in row A of the tip rack."""
    return np.array([TIP_RACK_XY[0] + (k - 4.5) * TIP_PITCH, TIP_RACK_XY[1] - 4.5 * TIP_PITCH, BENCH_TOP + TIP_RACK_H + (TIP_LENGTH - TIP_COLLAR_Z)])


def tube_inner_profile():
    """(z, r) knots in metres of a tube's liquid space, from the tube's tip upward (same shape as cad/build.py)."""
    z0, ri = (P.TUBE_LENGTH - P.TUBE_INNER_DEPTH) * MM, (P.TUBE_TIP_OD / 2 - 0.9) * MM
    arc = [(z0 + ri * (1 - math.cos(math.pi / 2 * k / 5)), ri * math.sin(math.pi / 2 * k / 5)) for k in range(1, 6)]
    return [(z0, 0.0002)] + arc + [(P.TUBE_CONE_H * MM, P.TUBE_CONE_TOP_ID / 2 * MM), (P.TUBE_LENGTH * MM, P.TUBE_MOUTH_ID / 2 * MM)]


def arm_base(side, X, Z, mount):
    """4x4 pose of an arm's base. side: -1 left, +1 right (seen from the robot, looking at the bench).
    mount: 'upright' (base axis up), 'tilt45' (base axis leaning 45 degrees toward the bench),
    'front' (base axis horizontal, pointing at the bench), 'side' (base axis horizontal, pointing outward)."""
    T = np.eye(4)
    T[:3, 3] = (X + side * ARM_DX, RAIL_Y, Z)
    t = {"upright": 0.0, "tilt45": 45.0, "front": 90.0}.get(mount)
    if t is not None:                       # rotate the base about x so its z leans toward +y
        a = math.radians(-t)
        T[:3, :3] = np.array([[1, 0, 0], [0, math.cos(a), -math.sin(a)], [0, math.sin(a), math.cos(a)]])
    elif mount == "side":                   # base z along +-x; base x up
        T[:3, :3] = np.array([[0, 0, side], [0, 1, 0], [-side, 0, 0]], float) if side > 0 else np.array([[0, 0, -1.0], [0, -1, 0], [-1, 0, 0]])
    else:
        raise ValueError(mount)
    return T
