"""Where things stand in the two-arm cell-culture scene.

Two Seeed Studio reBot Arm B601-RS arms are bolted to the bench FACING EACH OTHER, 0.90 m apart, each with its own
two-finger gripper and a RealSense D405 on the maker's wrist mount. Why facing: an arm of this kind can point its
gripper only in the vertical plane that runs outward from its own base axis (down, tilted outward, or level and
outward; never sideways: reach probe, 2026-11-25). Two arms that face each other share that plane along the line
between them, so one can hold a thing on that line while the other works on it from the other end.

What one arm reaches along its outward direction (tool point, height above the bench: distance from its axis):
  gripper straight down          30 mm: 0.12-0.42 m     80 mm: 0.12-0.37     130 mm: 0.17-0.32     higher: nowhere
  tilted 30 degrees outward      30-130 mm: 0.12-0.57    180 mm: 0.17-0.52    250 mm: 0.22-0.47
  tilted 45 degrees outward      30 mm: 0.27-0.67        130 mm: 0.17-0.62    250 mm: 0.17-0.57    320 mm: 0.22-0.47
  level, pointing outward        130 mm: 0.52-0.67       250 mm: 0.32-0.67    400 mm: 0.17-0.67    480 mm: 0.12-0.62

Why 0.90 m: an arm holding the pipette controller has the pipette's tip about 0.24 m beyond its hand, and its hand cannot
come nearer than about 0.3 m to its own axis at that height; closer together the tip would be over the other arm's base.
The shared work zone is the middle 0.3 m of the line; each arm reaches it tilted outward (straight down it reaches 0.42 m).
The incubator stands 0.56 m behind arm L: nearer, its door handle would swing in closer to the arm's axis than the arm can
reach with a level gripper (keeper's check, 2026-11-25: at 0.44 m the pull stopped 15 degrees open). Nothing stands where the incubator's outer door swings (a quarter circle of 0.35 m in front of it).

World frame as in the earlier scenes: x along the bench, y from its front edge into it, z up; bench top at 0.90 m.
"""
from __future__ import annotations

import math

import numpy as np

MM = 0.001
BENCH_TOP = 0.90
BENCH_LEN, BENCH_DEPTH = 2.0, 1.45
LINE_Y = 0.42                                   # the line between the two arms
ARMS = {"L": {"xy": (-0.45, LINE_Y), "yaw": 0.0},          # arm L's zero direction points along +x, at arm R
        "R": {"xy": (0.45, LINE_Y), "yaw": math.pi}}      # arm R's points along -x, at arm L

# ---- the incubator: a small benchtop one, standing behind arm L with its door facing the bench's front (-y), so that
# arm L faces it squarely when its first joint is turned a quarter turn. All in metres; x, y are of the world.
INC = {"x0": -0.485, "x1": -0.135,              # outer housing, left and right faces
       "front_y": 0.98, "depth": 0.34, "height": 0.42,
       "wall": 0.02, "panel_w": 0.0,           # (the display sits on the housing's top front edge)
       "door_t": 0.028, "handle_from_left": 0.035, "handle_z": (0.17, 0.33), "handle_standoff": 0.045, "handle_bar": 0.022,
       "door_gap": 0.002, "door_max_deg": 95.0, "glass_t": 0.006, "glass_inset": 0.045, "knob_from_left": 0.04, "knob_z": 0.21, "knob_len": 0.03, "knob_wing": (0.044, 0.012),
       "shelf_z": (0.14, 0.27)}
DOOR_CATCH_NM = 1.6          # torque that pulls the outer door's magnetic catch open (about 6 N at the handle)     [estimated]
DOOR_CATCH_DEG = 2.0
DOOR_FRICTION_NM = 0.05      # hinge friction of each door                                                           [estimated]
KNOB_FRICTION_NM = 0.06      # the latch knob turns stiffly                                                          [estimated]
KNOB_OPEN_DEG = 70.0         # turned this far (of 90) the latch's tongue is clear of the frame

# ---- the work zone on the line between the arms
FLASK_XY = (-0.08, LINE_Y)                      # the flask's middle when it is worked on; it lies along the line, neck toward arm R
TUBE_STAND_XY = (-0.08, LINE_Y)                 # the snap-cap tube's stand when it is worked on (task "open_tube")
PARK = {"flask": (0.0, 0.17), "tube": (0.20, 0.17), "rack_dy": -0.27}      # where they stand otherwise: along the bench's front
# The pipetting station is behind arm R (it alone works there): places given as (direction from arm R's axis as an angle
# in the world, from +x toward +y; distance from that axis).
BOTTLE_AT = (95.0, 0.60)                        # the media bottle
VESSEL_AT = (120.0, 0.60)                       # an empty open bottle to let liquid out into
DOCK_AT = (60.0, 0.36)                          # the controller's clip stand (the handle's place)
DOCK_HANDLE_H = 0.275                           # the handle's middle above the bench; a pipette on the controller then ends 55 mm above it
# The pipette rack holds the wrapped pipette on the line, leaning toward arm R: tip end down near arm L.
RACK = {"low_xy": (-0.20, LINE_Y), "low_z": 0.06, "slope_deg": 60.0}
CLIP_N = 5.0                 # force that pulls a thing out of a spring clip (rack, dock)                            [estimated]
WRAP_END_N = 3.0             # force that tears the wrapper's end piece off                                           [estimated]
WRAP_SLIDE_N = 1.2           # friction of the sleeve sliding along the pipette                                       [estimated]
NOSE_SEAT = (0.010, 0.018)   # the pipette's mouthpiece goes this deep into the controller's nose to hold
NOSE_RADIAL, NOSE_ANGLE_DEG = 0.0015, 5.0
PUMP_ML_S = 2.0              # the controller's pump

WRIST_RES = (1280, 720)                         # the two wrist cameras are the only cameras there are


def at(arm, deg, dist):
    """A place on the bench given as a direction and distance from an arm's axis: (x, y)."""
    a = ARMS[arm]["xy"]
    return (a[0] + dist * math.cos(math.radians(deg)), a[1] + dist * math.sin(math.radians(deg)))


def arm_base(arm):
    """4x4 pose of an arm's base frame in the world."""
    a = ARMS[arm]
    T = np.eye(4)
    c, s = math.cos(a["yaw"]), math.sin(a["yaw"])
    T[:3, :3] = [[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = (a["xy"][0], a["xy"][1], BENCH_TOP)
    return T


def rack_pose():
    """Pose of the wrapped pipette in the rack: its frame's origin (the tip's end) and axes; +z runs up the slope toward arm R."""
    a = math.radians(RACK["slope_deg"])
    z = np.array([math.cos(a), 0.0, math.sin(a)])
    y = np.array([0.0, 1.0, 0.0])
    R = np.stack([np.cross(y, z), y, z], axis=1)
    return np.array([RACK["low_xy"][0], RACK["low_xy"][1], BENCH_TOP + RACK["low_z"]]), R
