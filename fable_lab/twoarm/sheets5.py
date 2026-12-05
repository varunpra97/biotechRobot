"""Small copies of a picture tour's pictures on a few sheets, each labelled with its camera and number, so that the
teacher can choose which pictures to mark without opening them all.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/sheets5.py <tour folder> ...      -> sheet_1.jpg, sheet_2.jpg, ... in each
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import cv2
import numpy as np

for a in sys.argv[1:]:
    D = Path(a)
    views = json.loads((D / "views.json").read_text())["views"]
    tiles = []
    for v in views:
        if not v["ok"]:
            break               # an arm pressed on something here: the later pictures may show a moved scene and are left out
        for c in v["moved"]:
            im = cv2.resize(cv2.imread(str(D / f"obs_{v['k']:04d}_{c}W.png")), (480, 270), interpolation=cv2.INTER_AREA)
            cv2.rectangle(im, (0, 0), (150, 30), (0, 0, 0), -1)
            cv2.putText(im, f"{c}  k={v['k']}", (6, 22), cv2.FONT_HERSHEY_SIMPLEX, 0.7, (0, 255, 255), 2)
            tiles.append(im)
    n = 0
    for i in range(0, len(tiles), 12):
        part = tiles[i:i + 12]
        while len(part) % 4:
            part.append(np.zeros_like(tiles[0]))
        n += 1
        cv2.imwrite(str(D / f"sheet_{n}.jpg"), np.vstack([np.hstack(part[r:r + 4]) for r in range(0, len(part), 4)]), [cv2.IMWRITE_JPEG_QUALITY, 88])
    print(D.name, len(tiles), "pictures on", n, "sheets")
