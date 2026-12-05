"""Scene 4's command server with the plug and the socket placed over a WIDER range than the task's own (a stress set).

Runs fable_lab/scene_v4/sim/loop4_server.py unchanged except for the four lines that draw the layout from the seed:
    socket  +-15 mm, +-12 deg   ->  +-30 mm, +-30 deg
    plug    +-25 mm, +-20 deg   ->  +-45 mm, +-70 deg
Nothing in scene_v4 is edited: the source is read, those lines are replaced in memory, and it is run from here.
"""
import sys
from pathlib import Path

SRC = Path(__file__).resolve().parents[1] / "scene_v4" / "sim" / "loop4_server.py"
code = SRC.read_text()
import os
LEVEL = int(os.environ.get("USB_WIDE_LEVEL", "1"))          # 1: the ranges above; 2: socket +-40 mm, +-60 deg; plug +-60 mm, ANY direction
sw, sy, pw, py = (("0.030", "30.0", "0.045", "70.0") if LEVEL == 1 else ("0.040", "60.0", "0.060", "180.0"))
swaps = [("rng.uniform(-0.015, 0.015), L4.SOCKET_XY[1] + rng.uniform(-0.015, 0.015)", f"rng.uniform(-{sw}, {sw}), L4.SOCKET_XY[1] + rng.uniform(-{sw}, {sw})"),
         ("L4.SOCKET_YAW_DEG = float(rng.uniform(-12.0, 12.0))", f"L4.SOCKET_YAW_DEG = float(rng.uniform(-{sy}, {sy}))"),
         ("rng.uniform(-0.025, 0.025), L4.PLUG_XY[1] + rng.uniform(-0.025, 0.025)", f"rng.uniform(-{pw}, {pw}), L4.PLUG_XY[1] + rng.uniform(-{pw}, {pw})"),
         ("L4.PLUG_YAW_DEG = float(180.0 + rng.uniform(-20.0, 20.0))", f"L4.PLUG_YAW_DEG = float(180.0 + rng.uniform(-{py}, {py}))")]
for a, b in swaps:
    if code.count(a) != 1:
        sys.exit("server_wide.py: the layout lines of loop4_server.py have changed; update the swaps")
    code = code.replace(a, b)
sys.argv[0] = str(SRC)
exec(compile(code, str(SRC), "exec"), {"__name__": "__main__", "__file__": str(SRC)})
