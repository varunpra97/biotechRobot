"""Scene 4: plugging a USB Type-A cable into a socket. ONE Seeed Studio reBot Arm B601-RS bolted to an otherwise
empty desk (the arm, its gripper and its wrist camera are scene 3's), a USB-A socket fixed in a small upright block
on the desk with its opening facing SIDEWAYS (like a port on a device), and a USB-A plug lying flat on the desk at
the end of a short cable. One fixed third-person camera in front.

Frames (metres unless a name ends in _MM):
  world   x along the desk, y from its front edge into it, z up; desk top at layout2.BENCH_TOP.
  socket  origin at the centre of the opening, in the plane of the block's front face; +x points OUT of the opening,
          z up. A plug goes in along the socket's -x.
  plug    origin at the centre of the overmould's front face (where the metal shell begins); +x toward the shell's
          tip (the direction it is pushed in), z up when it lies the right way up. Fully in, the shell's tip is against
          the socket's back wall, OPEN_DEPTH_MM inside the block's face, and the plug's x is the socket's -x.

Dimensions. From the USB 2.0 specification's Series A drawings (quoted from memory, not re-read for this file):
plug shell 12.00 x 4.50 mm, receptacle opening 12.50 x 5.12 mm, receptacle tongue 1.84 mm thick, plug shell
11.75 mm long. Everything else is marked [estimated].
"""
from __future__ import annotations

import math

import numpy as np

MM = 0.001

# ---- the plug --------------------------------------------------------------------------------------------------
SHELL_W_MM, SHELL_H_MM, SHELL_LEN_MM = 12.00, 4.50, 11.75      # USB 2.0 spec, Series A plug
SHELL_WALL_MM = 0.30                                            # sheet-metal shell                          [estimated]
CAVITY_H_MM = 1.95                                              # room above the plug's plastic for the socket's tongue [estimated]
OVERMOULD_MM = (25.0, 16.0, 8.0)                                # length, width, thickness of the moulded grip [estimated: typical cable]
RELIEF_MM = (8.0, 6.0, 6.0)                                     # strain relief behind the overmould          [estimated]
PLUG_MASS = 0.008                                               # kg, plug with overmould                      [estimated]

# ---- the socket ------------------------------------------------------------------------------------------------
OPEN_W_MM, OPEN_H_MM = 12.50, 5.12                              # USB 2.0 spec, Series A receptacle
OPEN_DEPTH_MM = 10.0                                            # from the block's face to the back wall, where the shell's tip stops: FULLY IN.
                                                                # 1.75 mm of shell is then left showing, so the moulded grip stays clear of the
                                                                # lead-in lips (found by the keeper's check: with 12 mm the grip hit the lips) [estimated]
TONGUE_T_MM = 1.84                                              # USB 2.0 spec
TONGUE_W_MM, TONGUE_LEN_MM = 11.10, 8.0                         # [estimated]
FLARE_LEN_MM, FLARE_DEG = 1.5, 30.0                             # lead-in lips round the opening: 0.75 mm of capture a side [estimated]
BLOCK_MM = (30.0, 40.0, 30.0)                                   # depth (along the socket's x), width, height of the block the socket sits in
OPEN_CENTRE_H_MM = 15.0                                         # height of the opening's centre above the desk

# ---- the cable -------------------------------------------------------------------------------------------------
CABLE = True
CABLE_D_MM = 4.0                                                # [estimated: USB 2.0 cable]
CABLE_SEG_MM, CABLE_SEGS = 25.0, 12                             # 0.30 m of cable; its far end lies free on the desk
CABLE_KG_PER_M = 0.030                                          # [estimated]
CABLE_BEND_NM_PER_DEG = 2.0e-4                                  # per joint: bending stiffness E I = 2.9e-4 N m2 over one segment [estimated]
CABLE_DAMP = 4.0e-5                                             # N m s per degree per joint                    [estimated]
CABLE_INERTIA = 1.0e-6                                          # kg m2: turning inertia given to each segment. A segment's own (4e-8) is so
                                                                # small that the solver's joints go unstable (the same fault as the screw cap
                                                                # in scene 2); this makes the cable slower to swing, not stiffer or heavier.

# ---- friction ---------------------------------------------------------------------------------------------------
MU_OVERMOULD = 0.8                                              # PVC overmould on the gripper's fingers        [estimated]
MU_METAL = 0.3                                                  # shell in the socket                           [estimated]
MU_CABLE = 0.5                                                  # [estimated]

# ---- where things are (the server moves the socket and the plug a little, by seed) --------------------------------
SOCKET_XY = (-0.07, 0.40)        # centre of the socket's opening
SOCKET_YAW_DEG = 0.0             # direction the opening faces, from world +x
PLUG_XY = (0.08, 0.38)           # the plug's origin
PLUG_YAW_DEG = 180.0             # direction the plug's tip points, from world +x

# third-person camera: fixed, in front of the robot (beyond the far side of the desk), looking back at the arm
THIRD_EYE = (0.50, 1.00, 1.45)
THIRD_LOOK = (0.00, 0.38, 0.93)
THIRD_FOCAL_MM = 24.0


def pose(xy, yaw_deg, z):
    """4x4 pose of a frame standing at xy, turned yaw_deg about z, at height z."""
    a = math.radians(yaw_deg)
    T = np.eye(4)
    T[:3, :3] = [[math.cos(a), -math.sin(a), 0.0], [math.sin(a), math.cos(a), 0.0], [0.0, 0.0, 1.0]]
    T[:3, 3] = (xy[0], xy[1], z)
    return T


def socket_pose(desk_top):
    return pose(SOCKET_XY, SOCKET_YAW_DEG, desk_top + OPEN_CENTRE_H_MM * MM)


def plug_start_pose(desk_top):
    return pose(PLUG_XY, PLUG_YAW_DEG, desk_top + OVERMOULD_MM[2] / 2 * MM)


def plug_in_socket(T_plug, T_socket):
    """Where a plug is relative to a socket: how far in the shell's tip is (mm; OPEN_DEPTH_MM = fully), how far off the socket's axis
    sideways and in height (mm), and the angle between the plug's axis and the way in (degrees), and its roll."""
    Tr = np.linalg.inv(T_socket) @ T_plug
    tip = Tr[:3, 3] + Tr[:3, 0] * SHELL_LEN_MM * MM            # the shell's tip, in the socket's frame
    ang = math.degrees(math.acos(float(np.clip(-Tr[0, 0], -1.0, 1.0))))
    roll = math.degrees(math.acos(float(np.clip(Tr[2, 2], -1.0, 1.0))))
    return {"depth_mm": round(float(-tip[0]) * 1000, 2), "tip_side_mm": round(float(tip[1]) * 1000, 2), "tip_height_mm": round(float(tip[2]) * 1000, 2),
            "axis_error_deg": round(ang, 2), "roll_error_deg": round(roll, 2)}
