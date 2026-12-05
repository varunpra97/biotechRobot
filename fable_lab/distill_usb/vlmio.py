"""What the small model is asked and how its answer is read: shared by the server, the dataset builder and the trainer."""
from __future__ import annotations

import json
import re

FEATURES = {
    "plug_grip": "the middle of the top of the USB plug's black moulded grip",
    "plug_tip": "the middle of the free end of the USB plug's bright metal shell",
    "plug_cable": "the place where the cable leaves the USB plug's grip",
    "block_top": "the middle of the top face of the grey block",
    "block_front_edge": "the middle of the block's top edge that lies above the USB socket opening",
    "opening": "the middle of the USB socket opening in the block's upright face",
}
IN_W, IN_H = 960, 544            # what the model is shown (multiples of 32: 510 picture tokens)


def prompt(names):
    lines = "\n".join(f"- {n}: {FEATURES[n]}" for n in names)
    return ("This is a picture from a robot's camera of a desk with a USB plug on a cable and a grey block that has a USB socket "
            "opening in one upright face. The black shapes at the bottom, if any, are the robot's own fingers.\n"
            "Give the position of each of these in the picture:\n" + lines + "\n"
            "Answer with JSON only: {\"name\": [x, y], ...} with x across and y down, both from 0 to 1000 over the picture; "
            "use null for one that cannot be seen in this picture.")


def answer(points_px, box, names):
    """The answer text for training. points_px: name -> (u, v) in full-picture pixels or None; box: the shown region (x0, y0, x1, y1)."""
    x0, y0, x1, y1 = box
    out = {}
    for n in names:
        p = points_px.get(n)
        if p is None or not (x0 <= p[0] < x1 and y0 <= p[1] < y1):
            out[n] = None
        else:
            out[n] = [int(round((p[0] - x0) / (x1 - x0) * 1000)), int(round((p[1] - y0) / (y1 - y0) * 1000))]
    return json.dumps(out)


def parse(text, box, names):
    """Read the model's answer back into full-picture pixels. Returns (name -> (u, v) or None, ok)."""
    x0, y0, x1, y1 = box
    m = re.search(r"\{.*\}", text, re.S)
    out, ok = {n: None for n in names}, False
    if not m:
        return out, ok
    try:
        d = json.loads(m.group(0))
        ok = True
    except Exception:
        d = {}
        for n in names:                                     # salvage what can be read
            mm = re.search(rf'"{n}"\s*:\s*\[\s*(-?[\d.]+)\s*,\s*(-?[\d.]+)\s*\]', text)
            if mm:
                d[n] = [float(mm.group(1)), float(mm.group(2))]
    for n in names:
        v = d.get(n)
        if isinstance(v, (list, tuple)) and len(v) == 2 and all(isinstance(t, (int, float)) for t in v):
            out[n] = (x0 + float(v[0]) / 1000 * (x1 - x0), y0 + float(v[1]) / 1000 * (y1 - y0))
    return out, ok


def shown(img_bgr, box=None):
    """The region of the picture the model is shown, resized to IN_W x IN_H, as an RGB PIL image; and the box used."""
    import cv2
    from PIL import Image
    h, w = img_bgr.shape[:2]
    if box is None:
        box = (0, 0, w, h)
    x0, y0, x1, y1 = (int(round(v)) for v in box)
    x0, y0, x1, y1 = max(0, x0), max(0, y0), min(w, x1), min(h, y1)
    crop = img_bgr[y0:y1, x0:x1]
    interp = cv2.INTER_AREA if (x1 - x0) > IN_W else cv2.INTER_CUBIC
    return Image.fromarray(cv2.cvtColor(cv2.resize(crop, (IN_W, IN_H), interpolation=interp), cv2.COLOR_BGR2RGB)), (x0, y0, x1, y1)
