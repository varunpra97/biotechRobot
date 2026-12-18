"""Things the robot's computer and the GPU computer must do in exactly the same way.

Needs only numpy and OpenCV, so it runs on the MacBook too. Angles are degrees everywhere, in the
order of JOINTS (the order of rebot_dm_common.JOINTS).
"""
from __future__ import annotations

import base64

import cv2
import numpy as np

JOINTS = ["shoulder_pan", "shoulder_lift", "elbow_flex", "wrist_flex", "wrist_yaw", "wrist_roll", "gripper"]
ARM = slice(0, 6)
GRIPPER = 6
WIRE_JPG_QUALITY = 95       # for the small colour picture a model trained with train.py --wire-aug accepts
DEPTH_MAX_M = 0.60          # the D405 is a close-range camera; farther readings are clipped to this
IMAGENET_MEAN = np.array([0.485, 0.456, 0.406], np.float32)
IMAGENET_STD = np.array([0.229, 0.224, 0.225], np.float32)


def model_size(cam_w, cam_h, short_side=240):
    """The picture size the model sees: the camera's shape, short side 240, both sides a multiple of 8."""
    s = short_side / min(cam_w, cam_h)
    return int(round(cam_h * s / 8) * 8), int(round(cam_w * s / 8) * 8)          # (h, w)


def prep(rgb_bgr, depth_u16, depth_scale, hw):
    """Camera pictures -> the small arrays that are stored in a batch: colour uint8 [h, w, 3] (RGB) and
    depth uint16 [h, w] in units of 0.1 mm (0 = no reading). depth_u16 may be None."""
    h, w = hw
    rgb = cv2.cvtColor(cv2.resize(rgb_bgr, (w, h), interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB)
    if depth_u16 is None:
        d = np.zeros((h, w), np.uint16)
    else:
        d = cv2.resize(depth_u16, (w, h), interpolation=cv2.INTER_NEAREST).astype(np.float32) * (depth_scale / 1e-4)
        d = np.clip(d, 0, 65535).astype(np.uint16)
    return rgb, d


def small(rgb_bgr, depth_u16, hw):
    """Both pictures at the model's size, still BGR and camera units: what the robot's computer sends, so that
    little has to be packed, sent and unpacked (either may be None). prep() on a picture that already has this size changes nothing."""
    h, w = hw
    if rgb_bgr is not None and rgb_bgr.shape[:2] != (h, w):
        rgb_bgr = cv2.resize(rgb_bgr, (w, h), interpolation=cv2.INTER_AREA)
    if depth_u16 is not None and depth_u16.shape[:2] != (h, w):
        depth_u16 = cv2.resize(depth_u16, (w, h), interpolation=cv2.INTER_NEAREST)
    return rgb_bgr, depth_u16


def to_floats(rgb_u8, depth_01mm):
    """[..., h, w, 3] uint8 and [..., h, w] uint16 -> float32 [..., h, w, 4], colour normalised the ImageNet way,
    depth as a share of DEPTH_MAX_M (0 where the camera gave no reading)."""
    c = (rgb_u8.astype(np.float32) / 255.0 - IMAGENET_MEAN) / IMAGENET_STD
    d = np.clip(depth_01mm.astype(np.float32) * 1e-4 / DEPTH_MAX_M, 0.0, 1.0)
    return np.concatenate([c, d[..., None]], axis=-1)


def jpg_b64(rgb_bgr, quality=90):
    ok, buf = cv2.imencode(".jpg", rgb_bgr, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode the colour picture")
    return base64.b64encode(buf.tobytes()).decode()


def png_b64(depth_u16):
    ok, buf = cv2.imencode(".png", depth_u16, [cv2.IMWRITE_PNG_COMPRESSION, 1])
    if not ok:
        raise RuntimeError("could not encode the depth picture")
    return base64.b64encode(buf.tobytes()).decode()


def from_b64(text, depth=False):
    arr = np.frombuffer(base64.b64decode(text), np.uint8)
    img = cv2.imdecode(arr, cv2.IMREAD_UNCHANGED if depth else cv2.IMREAD_COLOR)
    if img is None:
        raise ValueError("picture could not be decoded")
    if depth and (img.dtype != np.uint16 or img.ndim != 2):
        raise ValueError("depth picture must be a 16-bit single-channel PNG")
    return img
