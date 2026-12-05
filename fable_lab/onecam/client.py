"""A driver's tools for a one-camera episode (wrist colour + depth): send a command, and work from the two pictures.

    python client.py <dir> send '<json>'        (or  send @file.json)
    python client.py <dir> crop <k> <u> <v> <half> [scale]
        an enlarged crop of the colour picture obs_k_W.png around pixel (u, v), with pixel ticks -> crop_k_u_v.png
    python client.py <dir> half <k>             a half-size copy of the colour picture -> half_k.png
    python client.py <dir> depthview <k> [near_m far_m]
        the depth picture obs_k_D.png drawn in colours you can look at (black = no reading) -> depthview_k.png
    python client.py <dir> depth <k> <u> <v> [r]
        the depth reading at pixel (u, v) (median of the readings within r pixels, default 2) and the 3-D point it
        gives in the robot's frame
    python client.py <dir> ray <k> <u> <v> <z>
        where the viewing ray through pixel (u, v) meets the level plane at height z (robot frame): for when there is
        no depth reading but the height is known
    python client.py <dir> tri <k1> <u1> <v1> <k2> <u2> <v2>
        the 3-D point seen at those pixels in two colour pictures (and how far the two viewing rays miss each other)
    python client.py <dir> project <k> <x> <y> <z>
        where a point of the robot's frame appears in picture k

Pixel (u, v) is counted from the top-left corner, in whole pixels of the 1280 x 720 picture as you read them off a crop's
ticks; fractions are allowed. (The tools take the middle of pixel u to be at u + 0.5.)
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def cam_of(D, k):
    c = json.loads((D / f"out_{int(k):04d}.json").read_text())["state"]["cameras"]["W"]
    return np.array(c["pos"]), np.array(c["R"]), float(c["focal_px"]), c["size"], c.get("depth", {})


def ray(D, k, u, v):
    p, R, f, (w, h), _ = cam_of(D, k)
    d = R @ np.array([(float(u) + 0.5 - w / 2) / f, (float(v) + 0.5 - h / 2) / f, 1.0])
    return p, d


def depth_point(D, k, u, v, r=2):
    """(point in the robot frame or None, depth along the camera axis in m, readings used, readings possible)."""
    import cv2
    p, R, f, (w, h), dd = cam_of(D, k)
    img = cv2.imread(str(D / f"obs_{int(k):04d}_D.png"), cv2.IMREAD_UNCHANGED)
    ui, vi = int(round(float(u))), int(round(float(v)))
    win = img[max(0, vi - r):vi + r + 1, max(0, ui - r):ui + r + 1].astype(np.float64)
    good = win[win > 0]
    if len(good) == 0:
        return None, None, 0, win.size
    z = float(np.median(good)) * dd.get("depth_unit_mm", 0.1) / 1000.0
    _, d = ray(D, k, u, v)
    return p + d * z, z, int(len(good)), int(win.size)


def main():
    D, op = Path(sys.argv[1]), sys.argv[2]
    if op == "send":
        s = sys.argv[3]
        cmd = json.loads(Path(s[1:]).read_text() if s.startswith("@") else s)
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
            if time.time() - t0 > 900:
                sys.exit("no reply within 900 s")
            time.sleep(0.3)
        time.sleep(0.1)
        r = json.loads(out.read_text())
        st = r["state"]
        a, g = st["arm"], st["gripper"]
        R = np.array(a["tool_axes_columns"])
        print(f"k={k}  t={st['sim_time_s']} s  jaw faces {g['between_jaw_faces_mm']} mm apart (commanded {g['commanded_mm']}), finger push {g['finger_push_N']} N")
        for res in r["results"]:
            print("  ", "ok " if res.get("ok") else "FAILED", json.dumps(res.get("move", {})), res.get("error", ""))
        print(f"   tool point {a['tool_point']}  z axis {np.round(R[:, 2], 3).tolist()}  y axis {np.round(R[:, 1], 3).tolist()}  least room on a joint {a['least_room_on_a_joint_deg']} deg")
        if "push_at_tool_N" in a:
            print(f"   push at the tool point {a['push_at_tool_N']} N")
        print("   pictures:", ", ".join(p.name for p in sorted(D.glob(f"obs_{k:04d}_*.png"))))
    elif op == "depth":
        k, u, v = sys.argv[3], float(sys.argv[4]), float(sys.argv[5])
        r = int(sys.argv[6]) if len(sys.argv) > 6 else 2
        P, z, n, m = depth_point(D, k, u, v, r)
        if P is None:
            print(f"no depth reading within {r} px of ({u}, {v})")
        else:
            print("point", np.round(P, 4).tolist(), " depth along the camera's axis %.4f m  (%d of %d readings in the window)" % (z, n, m))
    elif op == "ray":
        k, u, v, z = sys.argv[3], float(sys.argv[4]), float(sys.argv[5]), float(sys.argv[6])
        p, d = ray(D, k, u, v)
        t = (z - p[2]) / d[2]
        print("point", np.round(p + t * d, 4).tolist(), " %.3f m along the camera's axis" % t)
    elif op == "tri":
        k1, u1, v1, k2, u2, v2 = sys.argv[3:9]
        p1, d1 = ray(D, k1, u1, v1)
        p2, d2 = ray(D, k2, u2, v2)
        d1, d2 = d1 / np.linalg.norm(d1), d2 / np.linalg.norm(d2)
        t, *_ = np.linalg.lstsq(np.stack([d1, -d2], axis=1), p2 - p1, rcond=None)
        a, b = p1 + t[0] * d1, p2 + t[1] * d2
        print("point", np.round((a + b) / 2, 4).tolist(), " rays miss by %.1f mm" % (np.linalg.norm(a - b) * 1000),
              " angle between rays %.1f deg" % float(np.degrees(np.arccos(np.clip(d1 @ d2, -1, 1)))), " distances %.3f / %.3f m" % (t[0], t[1]))
    elif op == "project":
        k = sys.argv[3]
        p, R, f, (w, h), _ = cam_of(D, k)
        c = R.T @ (np.array([float(v) for v in sys.argv[4:7]]) - p)
        print("pixel (%.1f, %.1f)  depth along the camera's axis %.3f m" % (w / 2 - 0.5 + f * c[0] / c[2], h / 2 - 0.5 + f * c[1] / c[2], c[2]))
    elif op == "half":
        import cv2
        k = sys.argv[3]
        img = cv2.imread(str(D / f"obs_{int(k):04d}_W.png"))
        outp = D / f"half_{int(k):04d}.png"
        cv2.imwrite(str(outp), cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
        print("wrote", outp, "(half size: multiply pixel coordinates read from it by 2)")
    elif op == "depthview":
        import cv2
        k = sys.argv[3]
        _, _, _, _, dd = cam_of(D, k)
        z = cv2.imread(str(D / f"obs_{int(k):04d}_D.png"), cv2.IMREAD_UNCHANGED).astype(np.float32) * dd.get("depth_unit_mm", 0.1) / 1000.0
        ok = z > 0
        if not ok.any():
            print("no depth readings in this picture")
            return
        lo, hi = (float(sys.argv[4]), float(sys.argv[5])) if len(sys.argv) > 5 else (float(np.percentile(z[ok], 1)), float(np.percentile(z[ok], 99)))
        g = np.clip((z - lo) / max(hi - lo, 1e-6), 0, 1)
        col = cv2.applyColorMap((255 - g * 255).astype(np.uint8), cv2.COLORMAP_TURBO)
        col[~ok] = 0
        cv2.putText(col, "red = %.3f m (near)   blue = %.3f m (far)   black = no reading" % (lo, hi), (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (255, 255, 255), 2)
        outp = D / f"depthview_{int(k):04d}.png"
        cv2.imwrite(str(outp), col)
        print("wrote", outp, " readings on %.0f%% of the picture, from %.3f to %.3f m" % (100 * ok.mean(), float(z[ok].min()), float(z[ok].max())))
    elif op == "crop":
        import cv2
        k, u, v, half = sys.argv[3], int(float(sys.argv[4])), int(float(sys.argv[5])), int(sys.argv[6])
        scale = int(sys.argv[7]) if len(sys.argv) > 7 else 4
        img = cv2.imread(str(D / f"obs_{int(k):04d}_W.png"))
        h, w = img.shape[:2]
        x0, y0 = max(0, min(w - 2 * half, u - half)), max(0, min(h - 2 * half, v - half))
        c = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        stepv = max(5, (2 * half // 8) // 5 * 5)
        for g in range(0, 2 * half + 1, stepv):
            cv2.line(c, (g * scale, 0), (g * scale, 10), (0, 0, 255), 1)
            cv2.line(c, (0, g * scale), (10, g * scale), (0, 0, 255), 1)
            cv2.putText(c, str(x0 + g), (g * scale + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(c, str(y0 + g), (12, g * scale + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        outp = D / f"crop_{int(k):04d}_{u}_{v}.png"
        cv2.imwrite(str(outp), c)
        print("wrote", outp, "pixels x %d..%d, y %d..%d" % (x0, x0 + 2 * half, y0, y0 + 2 * half))
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
