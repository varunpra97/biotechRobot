"""What a stereo depth camera on the wrist would report, from the simulator's exact distances.

The simulator renders a perfect distance for every pixel. A real RealSense does not give that: it has a nearest
working distance, its error grows with the square of the distance, and the background just to the LEFT of anything
near has no reading at all (the second imager cannot see it). Those three limits are applied here so that nothing
built on the depth leans on accuracy a real camera will not have. Still cleaner than the real thing: no trouble with
shiny or clear plastic, no flying pixels.

Figures (Intel data sheets). D405 (the camera on the real robot's wrist, and the one the arm maker's wrist mount is made
for): 87 degrees across, colour and depth from the same imager so they line up exactly, depth from 7 cm, imagers 18 mm
apart, depth step 0.1 mm. D435 / D435i (kept for comparison): colour picture 69 x 42 degrees; depth stream 848 x 480 over
87 degrees lined up to the colour picture, so one depth reading covers about 2 x 2 colour pixels; no depth nearer than
about 19.5 cm; imagers 50 mm apart; depth step 1 mm. Matching error taken as 0.08 pixel for both.
"""
from __future__ import annotations

import numpy as np

CAMERAS = {
    "d435i": {"name": "RealSense D435i", "hfov_deg": 69.0, "min_m": 0.195, "max_m": 3.0, "baseline_m": 0.050, "subpixel": 0.08, "step_mm": 1.0, "depth_f_px": 447.0},
    "d405": {"name": "RealSense D405", "hfov_deg": 87.0, "min_m": 0.07, "max_m": 1.0, "baseline_m": 0.018, "subpixel": 0.08, "step_mm": 0.1, "depth_f_px": 674.0},
}
UNIT_MM = 0.1            # the saved picture's unit: value * 0.1 mm = distance along the camera's axis; 0 = no reading


def sense(z, f_px, cam, rng):
    """z: H x W true distances along the camera's axis (m). Returns uint16 in units of 0.1 mm, 0 where there is no reading."""
    import cv2
    c = CAMERAS[cam]
    z = np.array(z, np.float32)
    b = max(1, int(round(f_px / c["depth_f_px"])))            # colour pixels across one depth reading
    if b > 1:
        z = np.repeat(np.repeat(z[b // 2::b, b // 2::b], b, axis=0), b, axis=1)[:z.shape[0], :z.shape[1]]
    ok = np.isfinite(z) & (z > c["min_m"]) & (z < c["max_m"])
    zs = np.where(np.isfinite(z) & (z > 0.01), z, 1e3).astype(np.float32)
    # the background left of a near thing is hidden from the second imager: column u is seen there at u - disparity
    xr = np.arange(z.shape[1], dtype=np.float32)[None, :] - f_px * c["baseline_m"] / zs
    right_min = np.minimum.accumulate(xr[:, ::-1], axis=1)[:, ::-1]
    hidden = np.zeros_like(ok)
    hidden[:, :-1] = xr[:, :-1] > right_min[:, 1:] + 0.5
    ok &= ~hidden
    # matching error: grows with distance squared; neighbouring pixels share most of it (the matcher works on patches)
    h, w = z.shape
    coarse = rng.normal(0.0, 1.0, size=(h // 6 + 2, w // 6 + 2)).astype(np.float32)
    n = 0.85 * cv2.resize(coarse, (w, h), interpolation=cv2.INTER_CUBIC) + 0.5 * rng.normal(0.0, 1.0, size=(h, w)).astype(np.float32)
    zn = zs + n * zs * zs * c["subpixel"] / (c["depth_f_px"] * c["baseline_m"])
    step = c["step_mm"] / 1000.0
    zn = np.round(zn / step) * step
    return np.where(ok, np.clip(np.round(zn * 1000.0 / UNIT_MM), 1, 65535), 0).astype(np.uint16)


def describe(cam, f_px):
    c = CAMERAS[cam]
    k = c["subpixel"] / (c["depth_f_px"] * c["baseline_m"])
    return {"model": c["name"], "depth_picture": "obs_NNNN_D.png, 16-bit, lined up pixel for pixel with the colour picture obs_NNNN_W.png",
            "depth_unit_mm": UNIT_MM, "depth_step_mm": c["step_mm"], "no_reading_value": 0,
            "one_reading_covers_colour_pixels": max(1, int(round(f_px / c["depth_f_px"]))), "nearest_m": c["min_m"], "farthest_m": c["max_m"],
            "typical_error_mm": {f"at {d} m": round(1000 * k * d * d, 2) for d in (0.1, 0.2, 0.3, 0.5, 0.8) if d > c["min_m"]},
            "note": "distance is measured along the camera's axis (z of the camera frame), not along the ray. There is no reading "
                    "nearer than nearest_m, and none on the background just to the left of anything near (a second lens "
                    "cannot see it)."}
