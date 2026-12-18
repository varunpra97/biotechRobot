"""Does the code run end to end? A check of the PROGRAMS, with made-up pictures. It says nothing about
how well a model will drive the real arm: that needs real episodes.

    ../../../.venv-vlm/Scripts/python.exe check_code.py <empty work folder> [--steps 1500]

Made-up episodes: a coloured disc somewhere in the picture; the "arm" waits (as if Fable were thinking),
moves to a pose that depends on where the disc is, waits again, closes the gripper. Then: train, serve,
ask over HTTP, follow the answers with a pretend arm, upload an episode, try the Fable-calling rules.
"""
from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

import cv2
import numpy as np

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import episodes as E
from client import ChunkRunner, PolicyClient, PolicyError, limit
from drive import ModeStore, Recorder, Shared, Watch, run_local

RATE, W, H = 30, 848, 480


def picture(rng, px, py):
    img = np.full((H, W, 3), 120, np.uint8) + rng.integers(0, 12, (H, W, 3), dtype=np.uint8)
    depth = np.full((H, W), 2500, np.uint16)
    cv2.circle(img, (int(px), int(py)), 40, (40, 60, 230), -1)
    cv2.circle(depth, (int(px), int(py)), 40, 1800, -1)
    return img, depth


def goal(px, py):
    g = np.array([-20.0, -60.0, -80.0, 10.0, 0.0, 0.0, 0.0], np.float32)
    g[0] += 60.0 * (px / W - 0.5)
    g[1] += 40.0 * (py / H - 0.5)
    g[2] -= 30.0 * (py / H - 0.5)
    return g


def make_episode(root, k, rng):
    px, py = rng.uniform(80, W - 80), rng.uniform(80, H - 80)
    img, depth = picture(rng, px, py)
    start = np.array([0, -30, -40, 0, 0, 0, 0], np.float32) + rng.normal(0, 3, 7).astype(np.float32)
    start[6] = 0
    g = goal(px, py)
    w = E.EpisodeWriter(root, "reach the red disc", RATE, name=f"made_up_{k:03d}", notes="made-up pictures, code check only")
    n_wait, n_move, n_grip, n_end = 30, 60, 25, 30
    i = 0
    for phase, n in (("wait", n_wait), ("move", n_move), ("wait", 20), ("grip", n_grip), ("end", n_end)):
        for j in range(n):
            if phase == "move":
                s = (j + 1) / n
                s = 10 * s ** 3 - 15 * s ** 4 + 6 * s ** 5
                q = start + (g - start) * s
                cmd = q.copy()
            else:
                q = start.copy() if i < n_wait else g.copy()
                cmd = q.copy()
            if phase in ("grip", "end"):
                s = 1.0 if phase == "end" else (j + 1) / n
                q[6], cmd[6] = min(30.0, 60.0 * s), 60.0          # gripper stalls on the thing at 30, command stays 60
            w.add(i / RATE, q, cmd, img, depth, "fable")
            i += 1
    w.close(success=True)
    return px, py, start, g


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("work")
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--episodes", type=int, default=30)
    ap.add_argument("--ask-every", type=float, default=0.1, help="seconds between questions to the model in the pretend-arm run")
    a = ap.parse_args()
    work = Path(a.work)
    eps, model, up = work / "episodes", work / "model", work / "uploaded"
    rng = np.random.default_rng(0)
    results = {}

    if not eps.exists():
        for k in range(a.episodes):
            make_episode(eps, k, rng)
    ep = E.load(E.list_episodes(eps)[0])
    assert ep["q"].shape == (165, 7) and E.read_depth(ep["dir"], 0).dtype == np.uint16
    results["episodes written and read back"] = len(E.list_episodes(eps))

    if not (model / "model.pt").exists():
        subprocess.run([sys.executable, str(HERE / "train.py"), "--episodes", str(eps), "--out", str(model),
                        "--steps", str(a.steps), "--batch", "16", "--workers", "4"], check=True)
    report = json.loads((model / "report.json").read_text())
    results["held-out error, whole chunk, arm (deg): model vs do-not-move"] = (
        round(report["held_out"]["model"]["arm_whole_chunk_deg"], 2), round(report["held_out"]["do_not_move"]["arm_whole_chunk_deg"], 2))
    results["steps kept of total"] = (report["steps_kept"], report["steps_total"])

    token_file = work / "token.txt"
    srv = subprocess.Popen([sys.executable, str(HERE / "server.py"), "--model", str(model), "--port", "8771",
                            "--episodes", str(up), "--token-file", str(token_file)], stdout=subprocess.PIPE, text=True)
    try:
        line = srv.stdout.readline()
        assert "READY" in line, line
        cl = PolicyClient("http://127.0.0.1:8771", token_file.read_text().strip())
        h = cl.health()
        results["server"] = {k: h[k] for k in ("model", "tasks", "rate_hz", "chunk", "gpu_mb")}

        try:
            PolicyClient("http://127.0.0.1:8771", "wrong").act(np.zeros((H, W, 3), np.uint8), None, [0] * 7, "x")
            results["wrong token refused"] = False
        except PolicyError as e:
            results["wrong token refused"] = "401" in str(e)

        # a fresh layout, followed by a pretend arm that moves at most 90 deg/s toward what it is told
        px, py = 600.0, 150.0
        img, depth = picture(np.random.default_rng(99), px, py)
        g = goal(px, py)
        times = []
        for _ in range(20):
            t0 = time.perf_counter()
            r = cl.act(img, depth, [0, -30, -40, 0, 0, 0, 0], "reach the red disc")
            times.append(1000 * (time.perf_counter() - t0))
        results["one answer, ms: whole round trip median / worst, of which the model"] = (round(float(np.median(times)), 1), round(max(times), 1), r["ms"])
        results["fresh layout trusted"] = (r["trusted"], round(r["spread_deg"], 2), round(r["unfamiliar"], 4), h["limits"]["spread_deg"], h["limits"]["unfamiliar"])
        noise = np.random.default_rng(5).integers(0, 255, (H, W, 3), dtype=np.uint8)
        r2 = cl.act(noise, None, [0, -30, -40, 0, 0, 0, 0], "reach the red disc")
        results["noise picture flagged"] = (not r2["trusted"], r2["why"])
        try:
            cl.act(img, depth, [0] * 7, "a task it never saw")
            results["unknown task refused"] = False
        except PolicyError as e:
            results["unknown task refused"] = "400" in str(e)

        shared = Shared()
        shared.put_picture(img, depth)
        arm = {"q": np.array([0, -30, -40, 0, 0, 0, 0], np.float32), "cmd": None, "t": time.monotonic()}

        def read_q():
            now = time.monotonic()
            if arm["cmd"] is not None:
                arm["q"] = limit(arm["cmd"], arm["q"], 90.0 * (now - arm["t"]), -360, 360)
                arm["q"][6] = min(arm["q"][6], 30.0)                       # the pretend gripper stalls on the thing
            arm["t"] = now
            shared.put_picture(img, depth)                                 # a camera thread would do this
            return arm["q"]

        asked = []

        def judge(reason, text):
            asked.append(reason)
            return "done"

        rec = Recorder(shared, work / "recorded", "reach the red disc", RATE, name="local_run").start()
        out = run_local(task="reach the red disc", client=cl, shared=shared, read_q=read_q,
                        send_cmd=lambda c: arm.__setitem__("cmd", c.copy()), judge=judge, takeover=lambda *x: False,
                        limits_deg=([-360] * 7, [360] * 7), log=lambda s: None, watch=Watch(still_s=2.0, max_s=30.0),
                        ask_every_s=a.ask_every)
        ep_dir = rec.stop(success=True)
        err = np.abs(arm["q"][:6] - g[:6])
        results["pretend arm, local model: result / seconds / Fable asked"] = (out["result"], out["seconds"], asked)
        results["pretend arm end error (deg, worst arm joint) and gripper command"] = (round(float(err.max()), 2), round(float(arm["cmd"][6]), 1))
        rec_ep = E.load(ep_dir)
        results["recorded while driving: steps, rate"] = (len(rec_ep["t"]), round((len(rec_ep["t"]) - 1) / rec_ep["t"][-1], 1))

        results["episode upload, files"] = cl.upload_episode(ep_dir)
        results["uploaded episode loads"] = len(E.load(up / "local_run")["t"]) == len(rec_ep["t"])
    finally:
        srv.terminate()

    # link down: the server is gone now
    shared2 = Shared()
    shared2.put_picture(img, depth)
    shared2.put_robot(arm["q"])
    took = []
    out = run_local(task="reach the red disc", client=PolicyClient("http://127.0.0.1:8771", "x", timeout_s=0.5), shared=shared2,
                    read_q=lambda: arm["q"], send_cmd=lambda c: None, judge=lambda *x: "continue",
                    takeover=lambda reason, text: took.append(reason) or True, limits_deg=([-360] * 7, [360] * 7), log=lambda s: None)
    results["server gone -> Fable takeover"] = (out["result"], took, out["seconds"])

    w = Watch(untrusted_s=1.0)
    w.reset(0.0, np.zeros(7))
    bad = {"link_age_s": 0.1, "error": "", "trusted": False, "why": "test"}
    results["untrusted for 1 s -> Fable"] = (w.tick(0.5, bad, np.zeros(7)), w.tick(1.6, bad, np.ones(7) * 5)[0])

    ms = ModeStore(work / "mode.json")
    ms.set("local")
    results["mode kept across restart"] = ModeStore(work / "mode.json").get()

    print(json.dumps(results, indent=1, default=str))


if __name__ == "__main__":
    main()
