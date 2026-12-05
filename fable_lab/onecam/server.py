"""Scene 4 (USB plug) and scene 3 (tubes and centrifuge) as the real robot will see them: ONE camera, on the wrist,
giving a colour picture and a depth picture. No third-person camera reaches the driver.

Scene 3's and scene 4's own servers are not edited: this reads one of them, swaps the lines that differ, and runs it.
If those files change so that a swap no longer fits, this stops and says which.

What differs from the original servers:
  - the driver gets obs_NNNN_W.png (colour) and obs_NNNN_D.png (depth, see depthsim.py); the state lists one camera
  - the two videos the original servers record both include a third-person view. The user (2026-11-26): keep the
    recording, store it in a different directory, do not use it. They go to data/onecam/_third_person_not_used/<task>/
    (three levels above the episode folder). Nothing reads that folder: no driver, no label, no training, no report.
  - scene 3 gains the task "roundtrip": stand -> rotor, gripper taken clear, rotor -> stand; scored on both halves

    ../.venv-isaac/Scripts/python.exe fable_lab/onecam/server.py --scene usb  --out <dir> --seed N
    ../.venv-isaac/Scripts/python.exe fable_lab/onecam/server.py --scene tube --out <dir> --seed N --task roundtrip

ONECAM_CAMERA = d405 (default: the camera on the real robot's wrist, user's final choice on 2026-11-24, and the one the arm
maker's wrist mount is made for) or d435i.
"""
from __future__ import annotations

import os
import re
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
i = sys.argv.index("--scene")
SCENE = sys.argv[i + 1]
del sys.argv[i:i + 2]
CAMERA = os.environ.get("ONECAM_CAMERA", "d405")
SRC = HERE.parent / {"usb": "scene_v4/sim/loop4_server.py", "tube": "scene_v3/sim/loop3_server.py"}[SCENE]
code = SRC.read_text()


def swap(old, new, count=1, regex=False):
    global code
    n = len(re.findall(old, code, flags=re.S)) if regex else code.count(old)
    if n != count:
        sys.exit(f"onecam/server.py: expected {count} of this in {SRC.name}, found {n}; the file has changed:\n{old[:160]}")
    code = re.sub(old, lambda m: new, code, flags=re.S) if regex else code.replace(old, new)


# ---- one camera with depth
swap('    cams = {"W": wrist, "T": third}\n',
     '    cams = {"W": wrist}\n'
     '    wrist.add_distance_to_image_plane_to_frame()\n'
     '    import depthsim as _DS\n'
     '    _drng = np.random.default_rng(1000003 * largs.seed + 17)\n')
swap(r'\},\n\s*"T": \{\*\*T_POSE, "focal_px": T_FOCAL_PX, "size": list\(L3\.WRIST_RES\)\}\}\}',
     ',\n                                  "depth": _DS.describe(_CAMERA, W_FOCAL_PX)}}}', regex=True)
swap('        for c in cmd.get("cams", ["W", "T"]):\n'
     '            if c in cams:\n'
     '                img = np.asarray(cams[c].get_current_frame()["rgb"])[..., :3]\n'
     '                cv2.imwrite(str(D / f"obs_{k:04d}_{c}.png"), cv2.cvtColor(img, cv2.COLOR_RGB2BGR))\n',
     '        _fr = wrist.get_current_frame()\n'
     '        cv2.imwrite(str(D / f"obs_{k:04d}_W.png"), cv2.cvtColor(np.asarray(_fr["rgb"])[..., :3], cv2.COLOR_RGB2BGR))\n'
     '        _z = np.array(_fr["distance_to_image_plane"], dtype=np.float32).reshape(L3.WRIST_RES[1], L3.WRIST_RES[0])\n'
     '        cv2.imwrite(str(D / f"obs_{k:04d}_D.png"), _DS.sense(_z, W_FOCAL_PX, _CAMERA, _drng))\n')
swap(r'        "cameras": "W: a RealSense D405 colour camera.*?picture size\.",\n',
     '        "cameras": "ONE camera, W, on the gripper\'s body (wrist mount), looking along the fingers; the fingertips are in the "\n'
     '                   "bottom of its picture. It gives a colour picture and a depth picture of the same view. There is no other "\n'
     '                   "camera. Each reply\'s state gives the camera\'s pose (x right, y down, z forward in the picture), focal "\n'
     '                   "length in pixels, picture size, and what its depth can and cannot measure.",\n', regex=True)
# ---- the third-person recordings: kept, in a folder of their own that nothing uses
swap('    video = cv2.VideoWriter(str(D / "third_person.mp4")',
     '    _TP = D.parent.parent.parent / "_third_person_not_used" / D.parent.parent.name\n    _TP.mkdir(parents=True, exist_ok=True)\n'
     '    video = cv2.VideoWriter(str(_TP / (D.name + "_third_person.mp4"))')
swap('cv2.VideoWriter(str(D / "two_views.mp4")', 'cv2.VideoWriter(str(_TP / (D.name + "_two_views.mp4"))')
# ---- the camera model (field of view) before anything is built
head = f'_CAMERA = {CAMERA!r}\n'
if SCENE == "usb":
    swap('    B = S4.build()\n', '    L3.WRIST_HFOV_DEG = _DS0.CAMERAS[_CAMERA]["hfov_deg"]\n    B = S4.build()\n')
else:
    swap('    free, root, links, wrist, C, third = S3.build(largs.task)\n',
         '    L3.WRIST_HFOV_DEG = _DS0.CAMERAS[_CAMERA]["hfov_deg"]\n'
         '    free, root, links, wrist, C, third = S3.build("load" if largs.task == "roundtrip" else largs.task)\n')
    # ---- the round trip
    swap('choices=["load", "unload"]', 'choices=["load", "unload", "roundtrip"]')
    swap('    tasks = {"load": ',
         '    tasks = {"roundtrip": "A capped tube stands in the work stand on the bench. First put it into any free place of the "\n'
         '                          "centrifuge\'s rotor, seated all the way down in its bore, let go, and take the gripper at least "\n'
         '                          "60 mm clear of the tube (as if the centrifuge were now to run). Then take the same tube out of "\n'
         '                          "the rotor and stand it back upright in the work stand\'s hole, all the way down, and let go. The "\n'
         '                          "rotor\'s bores lean: a tube in the rotor has its cap toward the rotor\'s axis and its bottom outward.",\n'
         '             "load": ')
    swap('    def judge():\n        """Private: was the task done?"""\n',
         '    _mile = {}\n\n'
         '    def _in_rotor():\n'
         '        path, seat = free["stand 0"]\n'
         '        p = ls.get_prim_world_pose(path)\n'
         '        z = ls.quat_to_matrix(p[3:7])[:, 2]\n'
         '        best = None\n'
         '        for i in range(P.ROTOR_N):\n'
         '            e, ax, _ = L.rotor_bore(i)\n'
         '            d = float(np.linalg.norm(p[:3] - (e - ax * (P.TUBE_LENGTH - P.ROTOR_TUBE_ABOVE) * MM)))\n'
         '            if best is None or d < best["tip_from_seat_mm"] / 1000:\n'
         '                best = {"bore": i, "tip_from_seat_mm": round(d * 1000, 2), "axis_error_deg": round(math.degrees(math.acos(float(np.clip(z @ ax, -1, 1)))), 2)}\n'
         '        best["gripper_from_cap_mm"] = round(float(np.linalg.norm(pose(q=measured()[J])[:3, 3] - (p[:3] + z * P.TUBE_LENGTH * MM))) * 1000, 1)\n'
         '        best["seated"] = bool(best["tip_from_seat_mm"] < 0.6 and best["axis_error_deg"] < 1.5)\n'
         '        return best\n\n'
         '    def _milestone(k):\n'
         '        if largs.task != "roundtrip" or "loaded" in _mile:\n'
         '            return\n'
         '        r = _in_rotor()\n'
         '        if r["seated"] and r["gripper_from_cap_mm"] >= 60.0:\n'
         '            _mile["loaded"] = {"k": k, **r}\n\n'
         '    def judge():\n        """Private: was the task done?"""\n'
         '        if largs.task == "roundtrip":\n'
         '            path = free["stand 0"][0]\n'
         '            p = ls.get_prim_world_pose(path)\n'
         '            z = ls.quat_to_matrix(p[3:7])[:, 2]\n'
         '            back = seated_in_stand(path)\n'
         '            back["gripper_from_cap_mm"] = round(float(np.linalg.norm(pose(q=measured()[J])[:3, 3] - (p[:3] + z * P.TUBE_LENGTH * MM))) * 1000, 1)\n'
         '            back["jaws_commanded_mm"] = round(float(target[F[0]] + target[F[1]]) * 1000, 1)\n'
         '            back["back_in_stand"] = bool(back["tube_from_stand_seat_mm"] < 2.0 and back["tube_tilt_deg"] < 5.0 and back["gripper_from_cap_mm"] > 20.0)\n'
         '            return {"loaded": _mile.get("loaded"), "rotor_now": _in_rotor(), **back, "success": bool("loaded" in _mile and back["back_in_stand"])}\n')
    swap('            f.write(json.dumps({"k": k, **truth()}) + "\\n")\n',
         '            _milestone(k)\n            f.write(json.dumps({"k": k, **truth(), "loaded_at": (_mile.get("loaded") or {}).get("k")}) + "\\n")\n')

swap("from __future__ import annotations\n", "from __future__ import annotations\nimport sys as _s\n_s.path.insert(0, " + repr(str(HERE)) + ")\nimport depthsim as _DS0\n" + head)
if "--dry" in sys.argv:
    import ast
    ast.parse(code)
    print("swaps fit", SCENE, CAMERA)
    sys.exit(0)
sys.argv[0] = str(SRC)
sys.path.insert(0, str(SRC.parent))
exec(compile(code, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
