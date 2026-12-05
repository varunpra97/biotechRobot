"""A driver's tools for a two-arm episode (each arm has a wrist camera: colour + depth): send a command, and work from
the pictures. <cam> is L or R: the camera on arm L's or arm R's wrist.

    python client.py <dir> send '<json>'        (or  send @file.json)
    python client.py <dir> crop <cam> <k> <u> <v> <half> [scale]
        an enlarged crop of the colour picture obs_k_<cam>W.png around pixel (u, v), with pixel ticks -> crop_<cam>_k_u_v.png
    python client.py <dir> half <cam> <k>         a half-size copy of the colour picture -> half_<cam>_k.png
    python client.py <dir> depthview <cam> <k> [near_m far_m]
        the depth picture obs_k_<cam>D.png drawn in colours you can look at (black = no reading) -> depthview_<cam>_k.png
    python client.py <dir> depth <cam> <k> <u> <v> [r]
        the depth reading at pixel (u, v) (median of the readings within r pixels, default 2) and the 3-D point it
        gives in the robot's frame
    python client.py <dir> ray <cam> <k> <u> <v> <z>
        where the viewing ray through pixel (u, v) meets the level plane at height z (robot frame)
    python client.py <dir> tri <cam1> <k1> <u1> <v1> <cam2> <k2> <u2> <v2>
        the 3-D point seen at those pixels in two colour pictures (the two cameras, or one camera at two moments) and
        how far the two viewing rays miss each other
    python client.py <dir> project <cam> <k> <x> <y> <z>
        where a point of the robot's frame appears in that camera's picture k

Pixel (u, v) is counted from the top-left corner, in whole pixels of the 1280 x 720 picture as you read them off a crop's
ticks; fractions are allowed. (The tools take the middle of pixel u to be at u + 0.5.)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def cam_of(D, c, k):
    s = json.loads((D / f"out_{int(k):04d}.json").read_text())["state"]["cameras"][c + "W"]
    return np.array(s["pos"]), np.array(s["R"]), float(s["focal_px"]), s["size"], s.get("depth", {})


def ray(D, c, k, u, v):
    p, R, f, (w, h), _ = cam_of(D, c, k)
    return p, R @ np.array([(float(u) + 0.5 - w / 2) / f, (float(v) + 0.5 - h / 2) / f, 1.0])


def depth_point(D, c, k, u, v, r=2):
    """(point in the robot frame or None, depth along the camera axis in m, readings used, readings possible)."""
    import cv2
    _, _, _, _, dd = cam_of(D, c, k)
    img = cv2.imread(str(D / f"obs_{int(k):04d}_{c}D.png"), cv2.IMREAD_UNCHANGED)
    ui, vi = int(round(float(u))), int(round(float(v)))
    win = img[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1].astype(np.float64)
    good = win[win > 0]
    if len(good) == 0:
        return None, None, 0, win.size
    z = float(np.median(good)) * dd.get("depth_unit_mm", 0.1) / 1000.0
    p, d = ray(D, c, k, u, v)
    return p + d * z, z, int(len(good)), int(win.size)


def main():
    D, op = Path(sys.argv[1]), sys.argv[2]
    a = sys.argv[3:]
    if op == "send":
        cmd = json.loads(Path(a[0][1:]).read_text() if a[0].startswith("@") else a[0])
        k = 0
        while (D / f"cmd_{k:04d}.json").exists():
            k += 1
        (D / f"cmd_{k:04d}.json").write_text(json.dumps(cmd))
        if cmd.get("op") == "quit":
            print("quit sent")
            return
        out = D / f"out_{k:04d}.json"
        t0 = time.time()
        while not out.exists():
            if time.time() - t0 > 1500:
                sys.exit("no reply within 1500 s (the command may still be running: wait for the out file, do not send again)")
            time.sleep(0.3)
        time.sleep(0.1)
        r = json.loads(out.read_text())
        st = r["state"]
        print(f"k={k}  t={st['sim_time_s']} s  pump plunger at {st['pump']['plunger_ml']} ml")
        for res in r["results"]:
            print("  ", "ok " if res.get("ok") else "FAILED", json.dumps(res.get("move", {})), res.get("error", ""))
        for n in ("L", "R"):
            s, g = st["arms"][n], st["arms"][n]["gripper"]
            R = np.array(s["tool_axes_columns"])
            print(f"   arm {n}: tool point {s['tool_point']}  z axis {np.round(R[:, 2], 3).tolist()}  y axis {np.round(R[:, 1], 3).tolist()}  "
                  f"jaws {g['between_jaw_faces_mm']} mm (commanded {g['commanded_mm']}), finger push {g['finger_push_N']} N, least room on a joint {s['least_room_on_a_joint_deg']} deg")
        print("   pictures:", ", ".join(p.name for p in sorted(D.glob(f"obs_{k:04d}_*.png"))))
    elif op == "depth":
        c, k, u, v = a[0], a[1], float(a[2]), float(a[3])
        r = int(a[4]) if len(a) > 4 else 2
        P, z, n, m = depth_point(D, c, k, u, v, r)
        if P is None:
            print(f"no depth reading within {r} px of ({u}, {v})")
        else:
            print("point", np.round(P, 4).tolist(), " depth along the camera's axis %.4f m  (%d of %d readings in the window)" % (z, n, m))
    elif op == "ray":
        c, k, u, v, z = a[0], a[1], float(a[2]), float(a[3]), float(a[4])
        p, d = ray(D, c, k, u, v)
        t = (z - p[2]) / d[2]
        print("point", np.round(p + t * d, 4).tolist(), " %.3f m along the camera's axis" % t)
    elif op == "tri":
        p1, d1 = ray(D, a[0], a[1], a[2], a[3])
        p2, d2 = ray(D, a[4], a[5], a[6], a[7])
        d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
        t, *_ = np.linalg.lstsq(np.stack([d1, -d2], axis=1), p2 - p1, rcond=None)
        q1, q2 = p1 + t[0] * d1, p2 + t[1] * d2
        print("point", np.round((q1 + q2) / 2, 4).tolist(), " rays miss by %.1f mm" % (np.linalg.norm(q1 - q2) * 1000),
              " angle between rays %.1f deg" % float(np.degrees(np.arccos(np.clip(d1 @ d2, -1, 1)))), " distances %.3f / %.3f m" % (t[0], t[1]))
    elif op == "project":
        p, R, f, (w, h), _ = cam_of(D, a[0], a[1])
        c = R.T @ (np.array([float(v) for v in a[2:5]]) - p)
        print("pixel (%.1f, %.1f)  depth along the camera's axis %.3f m" % (w / 2 - 0.5 + f * c[0] / c[2], h / 2 - 0.5 + f * c[1] / c[2], c[2]))
    elif op == "half":
        import cv2
        c, k = a[0], a[1]
        outp = D / f"half_{c}_{int(k):04d}.png"
        cv2.imwrite(str(outp), cv2.resize(cv2.imread(str(D / f"obs_{int(k):04d}_{c}W.png")), (640, 360), interpolation=cv2.INTER_AREA))
        print("wrote", outp, "(half size: multiply pixel coordinates read from it by 2)")
    elif op == "depthview":
        import cv2
        c, k = a[0], a[1]
        _, _, _, _, dd = cam_of(D, c, k)
        z = cv2.imread(str(D / f"obs_{int(k):04d}_{c}D.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * dd.get("depth_unit_mm", 0.1) / 1000.0
        ok = z > 0
        if not ok.any():
            print("no depth readings in this picture")
            return
        lo, hi = (float(a[2]), float(a[3])) if len(a) > 3 else (float(np.percentile(z[ok], 1)), float(np.percentile(z[ok], 99)))
        g = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
        col = cv2.applyColorMap((255 - g * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        col[~ok] = 0
        cv2.putText(col, "red = %.3f m (near)   blue = %.3f m (far)   black = no reading" % (lo, hi), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        outp = D / f"depthview_{c}_{int(k):04d}.png"
        cv2.imwrite(str(outp), col)
        print("wrote", outp, " readings on %.0f%% of the picture, from %.3f to %.3f m" % (100 * ok.mean(), float(z[ok].min()), float(z[ok].max())))
    elif op == "crop":
        import cv2
        c, k, u, v, half = a[0], a[1], int(float(a[2])), int(float(a[3])), int(a[4])
        scale = int(a[5]) if len(a) > 5 else 4
        img = cv2.imread(str(D / f"obs_{int(k):04d}_{c}W.png"))
        h, w = img.shape[:2]
        x0, y0 = max(0, min(w - 2 * half, u - half)), max(0, min(h - 2 * half, v - half))
        im = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        stepv = max(5, (2 * half // 8) // 5 * 5)
        for g in range(0, 2 * half + 1, stepv):
            cv2.line(im, (g * scale, 0), (g * scale, 10), (0, 0, 255), 1)
            cv2.line(im, (0, g * scale), (10, g * scale), (0, 0, 255), 1)
            cv2.putText(im, str(x0 + g), (g * scale + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(im, str(y0 + g), (12, g * scale + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        outp = D / f"crop_{c}_{int(k):04d}_{u}_{v}.png"
        cv2.imwrite(str(outp), im)
        print("wrote", outp, "pixels x %d..%d, y %d..%d" % (x0, x0 + 2 * half, y0, y0 + 2 * half))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
