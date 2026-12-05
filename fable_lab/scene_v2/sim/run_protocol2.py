"""Run a chain of scripted primitives (skills2.py) in scene 2 and record what happened.

Starts the scene (loop2_server.py), runs the steps in order, stops at the first that fails, and writes status.json
(one entry per step with its measured outcome) and the third-person video into --out.

Usage (.venv-isaac, from the repo root):
    ..\\.venv-isaac\\Scripts\\python.exe fable_lab\\scene_v2\\sim\\run_protocol2.py --out ..\\data\\scene_v2\\runs\\test1 --steps open_tube_lid,load_rotor
"""
from __future__ import annotations

import argparse
import json
import os
import subprocess
import sys
import time
import traceback
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

LABELS = {"open_tube_lid": "open the tube's lid (two arms)", "load_rotor": "load the tube into the centrifuge rotor",
          "attach_tip": "put a tip on the pipette", "aspirate": "draw reagent into the tip", "dispense": "dispense into the sample tube",
          "eject_tip": "eject the tip into the bin"}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--steps", default=None, help="comma-separated primitive names (see skills2.PRIMITIVES)")
    ap.add_argument("--plan", default=None, help="plan file written by the web tool (lab_tool/protocol2.py)")
    ap.add_argument("--seed", type=int, default=1)
    args = ap.parse_args()
    out = Path(args.out).resolve()
    out.mkdir(parents=True, exist_ok=True)
    if args.plan:
        plan = json.loads(Path(args.plan).read_text())
        steps = [{**s, "state": "pending"} for s in plan["steps"]]
        text, commands = plan.get("text", ""), plan.get("descriptions") or [c.get("text", "") for c in plan.get("commands", [])]
    else:
        steps = [{"command": i, "prim": s.strip(), "label": LABELS.get(s.strip(), s.strip()), "state": "pending"}
                 for i, s in enumerate(x for x in (args.steps or "").split(",") if x.strip())]
        text, commands = args.steps or "", [s["label"] for s in steps]
    status = {"text": text, "commands": commands, "liquids": None, "planned_final": None,
              "scene": "scene 2: two-arm robot, snap-cap tubes, lidded centrifuge", "driver": "scripted primitives (use the simulator's true positions; inverse kinematics)",
              "state": "starting the simulator", "steps": steps, "started": time.strftime("%Y-%m-%d %H:%M:%S"), "error": None, "video": None, "result": None}

    def save():
        tmp = out / "status.tmp"
        for _ in range(40):
            try:
                tmp.write_text(json.dumps(status, indent=1))
                tmp.replace(out / "status.json")
                return
            except OSError:
                time.sleep(0.1)

    save()
    env = dict(os.environ, OMNI_KIT_ACCEPT_EULA="YES")
    log = open(out / "run.log", "w")
    srv = subprocess.Popen([sys.executable, str(HERE / "loop2_server.py"), "--out", str(out), "--seed", str(args.seed), "--task", "open",
                            "--X", "0.02", "--Z", "1.25", "--idle_s", "900"], stdout=log, stderr=subprocess.STDOUT, env=env)
    try:
        t0 = time.time()
        while not (out / "task.json").exists():
            if srv.poll() is not None:
                raise RuntimeError("the simulator stopped while starting (see run.log)")
            if time.time() - t0 > 600:
                raise RuntimeError("the simulator did not start within 10 minutes")
            time.sleep(0.5)
        import skills2
        bot = skills2.Bot(out)
        status["state"] = "running"
        save()
        for i, s in enumerate(steps):
            s["state"] = "running"
            status["current"] = i
            save()
            t1 = time.time()
            try:
                res = skills2.PRIMITIVES[s["prim"]](bot, **s.get("args", {}))
            except skills2.Stop as ex:
                res = {"ok": False, "stopped": str(ex)}
            except Exception as ex:
                res = {"ok": False, "exception": repr(ex), "traceback": traceback.format_exc()[-800:]}
            s["seconds_wall"] = round(time.time() - t1, 1)
            s["result"] = res
            s["state"] = "ok" if res.get("ok") else "failed"
            s["gap_between_arms_mm"] = bot.state.get("gap_between_arms_mm", {}).get("now")
            print(f"[protocol2] step {i + 1}/{len(steps)} {s['label']}: {s['state']} {json.dumps(res)[:300]}", flush=True)
            save()
            if not res.get("ok"):
                status["error"] = f"step {i + 1} ({s['label']}) failed"
                break
        status["result"] = "SUCCESS" if status["error"] is None else "FAILED"
    except Exception as ex:
        status["error"] = repr(ex)
        status["result"] = "FAILED"
    finally:
        k = 0
        while (out / f"cmd_{k:04d}.json").exists():
            k += 1
        (out / f"cmd_{k:04d}.json").write_text(json.dumps({"op": "quit"}))
        try:
            srv.wait(timeout=120)
        except Exception:
            srv.kill()
        log.close()
    raw = out / "third_person.mp4"
    if raw.exists():        # the simulator writes mp4v; browsers need H.264
        ff = Path(r"C:\Users\varun\workspace\BiotechRobot\.venv-isaaclab\Lib\site-packages\imageio_ffmpeg\binaries\ffmpeg-win-x86_64-v7.1.exe")
        try:
            if ff.exists():
                subprocess.run([str(ff), "-y", "-loglevel", "error", "-i", str(raw), "-vcodec", "libx264", "-pix_fmt", "yuv420p", "-crf", "23",
                                str(out / "protocol.mp4")], check=True, timeout=600)
        except Exception as ex:
            print("[protocol2] video conversion failed:", repr(ex), flush=True)
        status["video"] = str(out / "protocol.mp4") if (out / "protocol.mp4").exists() else str(raw)
    status["state"] = "done" if status["result"] == "SUCCESS" else "failed"
    save()
    print("PROTOCOL2", json.dumps({"result": status["result"], "error": status["error"],
                                   "steps": [(s["prim"], s["state"]) for s in steps]}), flush=True)


if __name__ == "__main__":
    main()
