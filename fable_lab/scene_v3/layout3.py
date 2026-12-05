"""Scene 3: the scene-2 bench worked by ONE Seeed Studio reBot Arm B601-RS bolted to the bench top, with the arm's
own two-finger gripper, a RealSense D405 on the maker's wrist mount, and one fixed third-person camera.

The bench objects are scene 2's (rack, work stand, centrifuge, pipette, tips); only where they stand changes: they
are drawn in around the arm, because a fixed arm with 0.75 m of reach cannot cover a 1.6 m bench. apply() moves
layout2's positions; call it after importing scene2 and before building the bench.

Where things stand follows from the arm's reach table (robot/rebot_reach.py; the arm's shoulder is only 145 mm above
the bench). With the gripper pointing STRAIGHT DOWN the tool point reaches 0.12-0.44 m from the arm's axis at 50 mm
above the bench, 0.12-0.40 m at 90 mm, only 0.20-0.32 m at 130 mm, and nowhere at 170 mm or higher. Tilted 30
degrees outward it reaches 0.16-0.52 m up to 210 mm; tilted 45 degrees, 0.20-0.60 m up to 250 mm. So the stand and
the rack, where tubes go straight down into holes and must be lifted a tube's length straight up, stand 0.27 m
from the arm; the centrifuge, whose bores are worked at 45 degrees, stands further off.

World frame as in scene 2: x along the bench, y from its front edge into it, z up; bench top at layout2.BENCH_TOP.
"""
from __future__ import annotations

import math
import sys
from pathlib import Path

import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE / "robot"))
import rebot_kin as K  # noqa: E402

ARM_XY = (0.0, 0.12)            # centre of the arm's base plate on the bench (the plate is 140 x 200 mm)
ARM_YAW = math.pi / 2           # the arm's zero direction (its base frame's +x) points into the bench (+y)

# the bench, as seen from above (metres):
STAND_XY = (0.0, 0.39)          # work stand, straight ahead of the arm, 0.27 m from its axis
RACK_XY = (0.207, 0.294)        # tube rack (centre of its grid), 0.27 m from the arm, ahead to the right
CF_XY = (-0.505, 0.125)         # centrifuge: front-left corner; its bowl's axis is then 0.40 m from the arm, to the left
PIP_HANG_XY = (0.54, 0.40)      # where the pipette hangs (its stand is to the right, out of the third-person camera's line of sight)
TIP_RACK_XY = (0.40, 0.17)
WASTE_BIN_XY = (0.56, 0.17)
TRAY_XY = (0.24, 0.12)

# tool frame in link 6: z out through the fingertips, y the closing direction; the tool point is on the gripper's
# axis TOOL_BACK behind the fingertips' ends, between the jaw faces
TOOL_BACK = 0.005
TOOL = np.eye(4)
TOOL[:3, 0], TOOL[:3, 1], TOOL[:3, 2] = -K.GRIPPER[:3, 2], K.GRIPPER[:3, 1], K.GRIPPER[:3, 0]
TOOL[:3, 3] = K.GRIPPER[:3, 3] - TOOL_BACK * K.GRIPPER[:3, 0]
FINGER_TRAVEL = 0.050           # each finger, from closed (jaw faces together) to open: 100 mm between the faces
FINGER_FORCE = 60.0             # N each finger can push with. The maker gives no figure.                    [estimated]

# third-person camera: fixed, in FRONT of the robot: beyond the far side of the bench, high and to the right, looking
# back at the arm, so that the gripper, the things on the bench and the inside of the centrifuge are in view past
# the centrifuge's open lid (as in scene 2). The driver has only this camera and the one on the wrist.
THIRD_EYE = (0.85, 1.15, 1.95)
THIRD_LOOK = (-0.10, 0.30, 0.98)
THIRD_FOCAL_MM = 19.0
# wrist camera: RealSense D405 colour stream (the maker's wrist mount). 1280 x 720, 87 degrees across (D405 data sheet)
WRIST_RES = (1280, 720)
WRIST_HFOV_DEG = 87.0


def arm_base(bench_top):
    """4x4 pose of the arm's base frame in the world."""
    T = np.eye(4)
    c, s = math.cos(ARM_YAW), math.sin(ARM_YAW)
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = (ARM_XY[0], ARM_XY[1], bench_top)
    return T


def apply(L):
    """Move scene 2's bench objects (module layout2, passed in) to where this scene has them."""
    P, MM, top = L.P, L.MM, L.BENCH_TOP
    L.STAND_ORIGIN = np.array([STAND_XY[0], STAND_XY[1], top])
    L.RACK_ORIGIN = np.array([RACK_XY[0], RACK_XY[1], top])
    L.CF_ORIGIN = np.array([CF_XY[0], CF_XY[1], top])
    L.ROTOR_ORIGIN = L.CF_ORIGIN + np.array([P.CF_W / 2, P.CF_BOWL_CENTER_Y, P.CF_DECK_H - P.ROTOR_TOP_BELOW_DECK]) * MM
    L.PIP_HANG = (PIP_HANG_XY[0], PIP_HANG_XY[1], L.PIP_HANG[2])
    L.PIP_STAND_XY = (PIP_HANG_XY[0], PIP_HANG_XY[1] + 0.09)
    L.TIP_RACK_XY = TIP_RACK_XY
    L.WASTE_BIN_XY = WASTE_BIN_XY
    L.TRAY_XY = TRAY_XY
