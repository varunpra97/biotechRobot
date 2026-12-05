"""Send one command to loop2_server.py and print the reply in short form; and two helpers for working from pictures.

    python loop2_client.py <dir> send '<json>'        (or  send @file.json)
    python loop2_client.py <dir> tri <k1> <cam1> <u1> <v1> <k2> <cam2> <u2> <v2>
        the point seen at pixel (u1, v1) in obs_k1_cam1 and at (u2, v2) in obs_k2_cam2, in the robot's frame
        (closest point between the two viewing rays, and how far the rays miss each other)
    python loop2_client.py <dir> project <k> <cam> <x> <y> <z>
        where a point of the robot's frame appears in obs_k_cam (pixels)
    python loop2_client.py <dir> half <k> <cam>          save a half-size copy of a picture as half_k_cam.png
    python loop2_client.py <dir> crop <k> <cam> <u> <v> <half> [scale]
        save an enlarged crop around a pixel, with pixel ticks, as crop_k_cam.png
"""
from __future__ import annotations

import json
import sys
import time
from pathlib import Path

import numpy as np


def cam_of(D, k, cam):
    c = json.loads((D / f"out_{int(k):04d}.json").read_text())["state"]["cameras"][cam]
    return np.array(c["pos"]), np.array(c["R"]), float(c["focal_px"]), c["size"]


def ray(D, k, cam, u, v):
    p, R, f, (w, h) = cam_of(D, k, cam)
    d = R @ np.array([(float(u) - w / 2) / f, (float(v) - h / 2) / f, 1.0])
    return p, d / np.linalg.norm(d)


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
        r = json.loads(out.read_text())
        st = r["state"]
        print(f"k={k}  t={st['sim_time_s']} s  rail {st['rail_x']:.3f}  lift {st['lift_z']:.3f}  " + (f"finger travel mm {st['gripper_finger_travel_mm']}" if 'gripper_finger_travel_mm' in st else 'hands') )
        for res in r["results"]:
            print("  ", "ok " if res.get("ok") else "FAILED", json.dumps(res.get("move", {})), res.get("error", ""))
        for arm, a in st["arms"].items():
            R = np.array(a["tool_axes_columns"])
            print(f"   {arm} tool point {a['tool_point']}  z axis {np.round(R[:, 2], 3).tolist()}  y axis {np.round(R[:, 1], 3).tolist()}")
        g = st.get("gap_between_arms_mm")
        if g:
            print(f"   gap between the arms: now {g['now']} mm ({g['between']}), smallest during this command {g['smallest_this_command']} mm")
        print("   pictures:", ", ".join(p.name for p in sorted(D.glob(f"obs_{k:04d}_*.png"))))
    elif op == "tri":
        k1, c1, u1, v1, k2, c2, u2, v2 = sys.argv[3:11]
        p1, d1 = ray(D, k1, c1, u1, v1)
        p2, d2 = ray(D, k2, c2, u2, v2)
        A = np.stack([d1, -d2], axis=1)
        t, *_ = np.linalg.lstsq(A, p2 - p1, rcond=None)
        a, b = p1 + t[0] * d1, p2 + t[1] * d2
        ang = float(np.degrees(np.arccos(np.clip(d1 @ d2, -1, 1))))
        print("point", np.round((a + b) / 2, 4).tolist(), " rays miss by %.1f mm" % (np.linalg.norm(a - b) * 1000),
              " angle between rays %.1f deg" % ang, " distances %.3f / %.3f m" % (t[0], t[1]))
    elif op == "project":
        k, cam = sys.argv[3], sys.argv[4]
        p, R, f, (w, h) = cam_of(D, k, cam)
        c = R.T @ (np.array([float(v) for v in sys.argv[5:8]]) - p)
        print("pixel (%.1f, %.1f)  depth %.3f m" % (w / 2 + f * c[0] / c[2], h / 2 + f * c[1] / c[2], c[2]))
    elif op == "half":
        import cv2
        k, cam = sys.argv[3], sys.argv[4]
        img = cv2.imread(str(D / f"obs_{int(k):04d}_{cam}.png"))
        outp = D / f"half_{int(k):04d}_{cam}.png"
        cv2.imwrite(str(outp), cv2.resize(img, (640, 360), interpolation=cv2.INTER_AREA))
        print("wrote", outp, "(half size: multiply pixel coordinates read from it by 2)")
    elif op == "crop":
        import cv2
        k, cam, u, v, half = sys.argv[3], sys.argv[4], int(float(sys.argv[5])), int(float(sys.argv[6])), int(sys.argv[7])
        scale = int(sys.argv[8]) if len(sys.argv) > 8 else 4
        img = cv2.imread(str(D / f"obs_{int(k):04d}_{cam}.png"))
        h, w = img.shape[:2]
        x0, y0 = max(0, min(w - 2 * half, u - half)), max(0, min(h - 2 * half, v - half))
        c = cv2.resize(img[y0:y0 + 2 * half, x0:x0 + 2 * half], None, fx=scale, fy=scale, interpolation=cv2.INTER_CUBIC)
        stepv = max(5, (2 * half // 8) // 5 * 5)
        for g in range(0, 2 * half + 1, stepv):
            cv2.line(c, (g * scale, 0), (g * scale, 10), (0, 0, 255), 1)
            cv2.line(c, (0, g * scale), (10, g * scale), (0, 0, 255), 1)
            cv2.putText(c, str(x0 + g), (g * scale + 2, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
            cv2.putText(c, str(y0 + g), (12, g * scale + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.4, (0, 0, 255), 1)
        outp = D / f"crop_{int(k):04d}_{cam}.png"
        cv2.imwrite(str(outp), c)
        print("wrote", outp, "pixels x %d..%d, y %d..%d" % (x0, x0 + 2 * half, y0, y0 + 2 * half))


if __name__ == "__main__":
    main()
