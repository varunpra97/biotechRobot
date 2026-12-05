"""DEVELOPMENT ONLY: seed points from simple blob finding, to debug the recipe's moves without the small model or the teacher.
Never used for a reported result."""
import cv2
import numpy as np


def seeds(gray):
    h, w = gray.shape
    out = {"plug_grip": None, "plug_tip": None, "plug_cable": None, "block_top": None, "opening": None}
    m = ((gray > 60) & (gray < 135)).astype(np.uint8)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    n, lab, st, cen = cv2.connectedComponentsWithStats(m)
    if n > 1:
        i = 1 + int(np.argmax(st[1:, cv2.CC_STAT_AREA]))
        if st[i, cv2.CC_STAT_AREA] > 800:
            out["block_top"] = (float(cen[i][0]), float(cen[i][1]))
            cs, _ = cv2.findContours((lab == i).astype(np.uint8), cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
            hull = np.zeros_like(m)
            cv2.fillConvexPoly(hull, cv2.convexHull(max(cs, key=cv2.contourArea)), 1)
            hull = cv2.erode(hull, np.ones((5, 5), np.uint8))
            odd = (((gray < 60) | (gray > 125)) & (hull > 0)).astype(np.uint8)
            n2, lab2, st2, cen2 = cv2.connectedComponentsWithStats(odd)
            if n2 > 1:
                j = 1 + int(np.argmax(st2[1:, cv2.CC_STAT_AREA]))
                if st2[j, cv2.CC_STAT_AREA] > 10:
                    out["opening"] = (float(cen2[j][0]), float(cen2[j][1]))
    d = (gray < 70).astype(np.uint8)
    n, lab, st, cen = cv2.connectedComponentsWithStats(d)
    best = None
    for i in range(1, n):
        x, y, bw, bh, a = st[i]
        if y + bh >= h - 2 or x <= 1 or x + bw >= w - 1 or a < 150:        # the fingers reach the picture's edge
            continue
        if out["block_top"] is not None and abs(cen[i][0] - out["block_top"][0]) < 60 and abs(cen[i][1] - out["block_top"][1]) < 60:
            continue
        if best is None or a > st[best, cv2.CC_STAT_AREA]:
            best = i
    if best is not None:
        ys, xs = np.where(lab == best)
        P = np.stack([xs, ys], axis=1).astype(float)
        c = P.mean(axis=0)
        _, _, vt = np.linalg.svd(P - c, full_matrices=False)
        ax = vt[0]
        L = float(np.ptp((P - c) @ ax))
        lv = []
        for s in (1, -1):
            q = c + s * ax * 0.8 * L
            lv.append(float(gray[int(np.clip(q[1], 0, h - 1)), int(np.clip(q[0], 0, w - 1))]))
        s = 1 if lv[0] > lv[1] else -1
        out["plug_grip"] = (float(c[0]), float(c[1]))
        out["plug_tip"] = tuple((c + s * ax * 0.85 * L).tolist())
        out["plug_cable"] = tuple((c - s * ax * 0.75 * L).tolist())
    return out
