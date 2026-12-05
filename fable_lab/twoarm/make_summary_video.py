"""One video of the six two-arm primitives, each driven by Fable 5.2 and by the local model with its recipe.

    ../.venv-vlm/Scripts/python.exe fable_lab/twoarm/make_summary_video.py [out.mp4] [--only N]

Built only from the wrist-camera recordings (`<task>/episodes/_videos/*_wrist_views.mp4`, and `_replays/` for the
three Fable episodes that were recorded before the wrist-only rule: see replay5.py). Nothing here reads a
third-person recording. The labels come from the episodes' own files (commands, the recipe's log) and, for the
"scored" line at the end of each clip, from the simulator's private scoring: display only, nothing drives from it.
"""
from __future__ import annotations

import json
import subprocess
import sys
from pathlib import Path

import cv2
import imageio_ffmpeg
import numpy as np
from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[3]
DATA = ROOT / "data" / "twoarm"
K = 1.5                                  # 1920 x 900: the wrist pictures at the size they were recorded
W, H, FPS = 1920, 900, 30
TOP, PANE_H = 96, 540
BOT = TOP + PANE_H
FONT = "C:/Windows/Fonts/segoeui.ttf"
BOLD = "C:/Windows/Fonts/segoeuib.ttf"
PURPLE, GREEN, ORANGE = (126, 87, 194), (46, 160, 90), (230, 140, 30)
BG = (18, 20, 24)


def font(size, bold=False):
    return ImageFont.truetype(BOLD if bold else FONT, int(size * K))


def px(v):
    return int(v * K)


def rows(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()] if p.exists() else []


TASKS = {
    "incubator": ("Open the incubator", "outer door, then the latch knob, then the glass door",
                  lambda j: f"outer door {j['outer_door_deg']:.0f}\u00b0, latch knob turned {j['knob_deg']:.0f}\u00b0, glass door {j['glass_door_deg']:.0f}\u00b0"),
    "uncap_flask": ("Unscrew the flask cap", "one arm holds the flask, the other turns the cap off",
                    lambda j: f"cap turned {j['cap_turned_deg']:.0f}\u00b0 and lifted off, {j['spilled_ml']:.1f} ml spilled"),
    "tilt_flask": ("Tilt the flask, draw with the pipette", "one arm tilts the flask, the other draws the medium from the corner",
                   lambda j: f"{j['in_pipette_ml']:.1f} ml drawn, {j['medium_left_in_flask_ml']:.1f} ml left in the flask, {j['spilled_ml']:.1f} ml spilled"),
    "attach_pipette": ("Unwrap the pipette, attach it to the controller", "end piece off, pipette into the controller, sleeve pulled off",
                       lambda j: "pipette seated in the controller, end piece and sleeve off" if j["pipette_seated"] and not j["sleeve_on"] and not j["end_on"] else "see the scoring row"),
    "pipette_transfer": ("Pipette from bottle to bottle", "draw 5 ml from the media bottle, let it out into the empty bottle",
                         lambda j: f"{j['in_vessel_ml']:.1f} ml in the second bottle, {j['let_out_outside_ml']:.1f} ml let out outside"),
    "open_tube": ("Open the snap-cap tube", "one arm steadies the tube, the other pushes the lid open",
                  lambda j: f"lid open {j['lid_open_deg']:.0f}\u00b0, tube stayed in its stand"),
}
ORDER = ["incubator", "uncap_flask", "tilt_flask", "attach_pipette", "pipette_transfer", "open_tube"]
#          task: (Fable episode, where it is, Fable tokens, local episode)
PICK = {
    "incubator": ("fable_02", "_replays", 195839, "b1_01"),
    "uncap_flask": ("fable_02", "_replays", 138360, "b1_01"),
    "tilt_flask": ("fable_01", "episodes", 343211, "b1_01"),
    "attach_pipette": ("fable_01", "_replays", 385899, "b1_01"),
    "pipette_transfer": ("fable_02", "episodes", 165421, "b1_01"),
    "open_tube": ("fable_04", "episodes", 227251, "b1_01"),
}
SPEED = {"open_tube": 4}                # the tube takes 74 s in all: shown slower than the rest
TAKEOVER = ("incubator", "b1_02", 181610)


def ep_paths(task, ep, where):
    base = DATA / task / "episodes" if where == "episodes" else DATA / "_replays" / task
    return base / ep, base / "_videos" / f"{ep}_wrist_views.mp4", base / "_private" / "episodes.jsonl"


def summarize(cmd):
    if cmd.get("op") == "look":
        return "take pictures"
    if cmd.get("op") == "quit":
        return "finished"
    parts = []
    for m in cmd.get("moves", []):
        if "wait" in m:
            continue
        if "pump_ml" in m:
            s = f"pump to {m['pump_ml']:g} ml"
        elif "both" in m:
            s = "both arms move together"
        elif "grip_mm" in m:
            s = f"arm {m['arm']} jaws to {m['grip_mm']:g} mm"
        elif "turn_tool" in m and not any(m.get("d", [0, 0, 0])):
            s = f"arm {m['arm']} turns its gripper"
        else:
            s = f"arm {m['arm']} moves"
        if not parts or parts[-1] != s:
            parts.append(s)
    out = " \u00b7 ".join(parts) or "wait"
    return out if len(out) <= 96 else out[:95].rsplit(" \u00b7 ", 1)[0] + " \u00b7 \u2026"


class Episode:
    def __init__(self, task, ep, where):
        self.task, self.ep = task, ep
        self.dir, self.video, priv = ep_paths(task, ep, where)
        assert self.video.exists(), self.video
        self.cmds, self.t_end = [], []
        k = 0
        while (self.dir / f"cmd_{k:04d}.json").exists():
            c = json.loads((self.dir / f"cmd_{k:04d}.json").read_text())
            o = self.dir / f"out_{k:04d}.json"
            if c.get("op") == "quit" or not o.exists():
                break
            self.cmds.append(c)
            self.t_end.append(float(json.loads(o.read_text())["state"]["sim_time_s"]))
            k += 1
        self.mtime = [(self.dir / f"cmd_{i:04d}.json").stat().st_mtime for i in range(len(self.cmds))]
        j = [r for r in rows(priv) if r.get("dir") == ep]
        assert j, f"no scoring row for {task} {ep}"
        self.judge = j[-1]
        st = self.dir / "recipe_state.json"
        self.state = json.loads(st.read_text(encoding="utf-8")) if st.exists() else None
        self.seed = self.judge["seed"]

    def cmd_at(self, t):
        for k, te in enumerate(self.t_end):
            if t <= te + 1e-6:
                return k
        return len(self.t_end) - 1

    def phase_of(self, k):
        """The recipe's step that command k belongs to (the recipe logs each step as it ends)."""
        log = self.state["log"]
        for e in log:
            if e["t"] > self.mtime[k] + 0.3:        # a step's line is written just before the next step's first command
                return e["phase"]
        if self.state.get("teacher"):
            return self.state["teacher"][0]["phase"]
        return log[-1]["phase"] if log else None


def text_layer(draw_fn, cache={}, key=None):
    if key not in cache:
        im = Image.new("RGB", (W, H), BG)
        draw_fn(ImageDraw.Draw(im))
        cache[key] = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR)
    return cache[key]


def frame_layout(title, badge, colour, line1, line2, foot_l, foot_r, c1=(240, 240, 240)):
    def draw(d):
        d.text((px(20), px(13)), title, font=font(28, True), fill=(240, 240, 240))
        f = font(19, True)
        w = d.textlength(badge, font=f)
        d.rounded_rectangle((W - w - px(44), px(14), W - px(16), px(50)), px(8), fill=colour)
        d.text((W - w - px(30), px(19)), badge, font=f, fill=(255, 255, 255))
        for text, size, bold, y, col in ((line1, 25, True, 12, c1), (line2, 19, False, 50, (170, 176, 186) if c1 == (240, 240, 240) else (235, 235, 235))):
            f = font(size, bold)
            while d.textlength(text, font=f) > W - px(40) and size > 12:
                size -= 1
                f = font(size, bold)
            d.text((px(20), BOT + px(y)), text, font=f, fill=col)
        d.text((px(20), BOT + px(112)), foot_l, font=font(19), fill=(210, 214, 220))
        f = font(19, True)
        d.text((W - px(20) - d.textlength(foot_r, font=f), BOT + px(112)), foot_r, font=f, fill=colour)
        d.text((px(20), BOT + px(144)), "Simulation (Isaac Sim). Two reBot B601 arms, one RealSense D405 on each wrist. These two wrist views are all the driver gets.",
               font=font(15), fill=(120, 126, 136))
    return text_layer(draw, key=(title, badge, colour, line1, line2, foot_l, foot_r, c1))


def card(lines, seconds, out):
    im = Image.new("RGB", (W, H), BG)
    d = ImageDraw.Draw(im)
    total = sum(px(sz + gap) for _, sz, _, gap, _ in lines)
    y = (H - total) // 2
    for text, sz, bold, gap, col in lines:
        f = font(sz, bold)
        d.text(((W - d.textlength(text, font=f)) // 2, y), text, font=f, fill=col)
        y += px(sz + gap)
    fr = cv2.cvtColor(np.asarray(im), cv2.COLOR_RGB2BGR).tobytes()
    for _ in range(int(seconds * FPS)):
        out.write(fr)


def mmss(t):
    return f"{int(t) // 60}:{int(t) % 60:02d}"


def clip(E, n_of, driver, tokens, out, note=""):
    """driver: 'fable', 'local' or 'takeover' (local until the recipe's stop, Fable after it)."""
    name = TASKS[E.task][0]
    title = f"{n_of}  {name}" if "/" in n_of else f"{n_of}: {name}"
    speed = SPEED.get(E.task, 8)
    stride = speed * 15 // FPS
    cap = cv2.VideoCapture(str(E.video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    total = n / 15.0
    n_cmd = len(E.cmds)
    first_fable = E.state["teacher"][0]["commands_so_far"] if driver == "takeover" else (0 if driver == "fable" else 10 ** 6)
    told = False
    f = -1
    while True:
        ok = True
        for _ in range(stride):
            ok = cap.grab()
            if not ok:
                break
            f += 1
        if not ok:
            break
        ok, src = cap.retrieve()
        if not ok:
            break
        t = (f + 1) / 15.0
        k = E.cmd_at(t)
        by_fable = k >= first_fable
        if by_fable:
            colour = PURPLE if driver == "fable" else ORANGE
            badge = "FABLE 5.2 DRIVING" if driver == "fable" else "RECIPE STOPPED: FABLE 5.2 TOOK OVER"
            line1 = f"Fable's command {k - first_fable + 1} of {n_cmd - first_fable}"
            tok = f"Fable tokens for this episode: {tokens:,}"
        else:
            colour = GREEN
            badge = "LOCAL MODEL + RECIPE, NO FABLE CALL" if driver == "local" else "LOCAL MODEL + RECIPE"
            ph = E.phase_of(k)
            line1 = ("Recipe step " + ph.split(" ", 1)[0] + ": " + ph.split(" ", 1)[1]) if ph else f"Recipe command {k + 1} of {n_cmd}"
            tok = "Fable tokens for this episode: 0" if driver == "local" else "Fable tokens so far: 0"
        foot = f"layout seed {E.seed}{note}  ·  simulated time {mmss(t)} of {mmss(total)}  ·  shown at {speed}x"

        def compose(l1, l2, c1=(240, 240, 240)):
            fr = frame_layout(title, badge, colour, l1, l2, foot, tok, c1).copy()
            fr[TOP:BOT] = src if src.shape[:2] == (PANE_H, W) else cv2.resize(src, (W, PANE_H), interpolation=cv2.INTER_AREA)
            x0, x1, y = px(20), W - px(20), BOT + px(92)
            cv2.rectangle(fr, (x0, y), (x1, y + px(6)), (60, 62, 68), -1)
            t_sw = E.t_end[first_fable - 1] if driver == "takeover" else 0.0      # the recipe's part stays green
            cv2.rectangle(fr, (x0, y), (x0 + int((x1 - x0) * min(t, t_sw) / total), y + px(6)), GREEN[::-1], -1)
            if t > t_sw:
                cv2.rectangle(fr, (x0 + int((x1 - x0) * t_sw / total), y), (x0 + int((x1 - x0) * t / total), y + px(6)), colour[::-1], -1)
            for te in E.t_end[:-1]:
                x = x0 + int((x1 - x0) * te / total)
                cv2.line(fr, (x, y - px(3)), (x, y + px(9)), (150, 150, 150), 1)
            return fr.tobytes()

        if driver == "takeover" and by_fable and not told:
            told = True
            r = E.state["teacher"][0]["reason"]
            b = compose("The recipe's own check failed here: it stopped and called Fable", (r[:1].upper() + r[1:]) if len(r) < 125 else r[:123] + "…", ORANGE)
            for _ in range(int(4 * FPS)):
                out.write(b)
        out.write(compose(line1, summarize(E.cmds[k])))
    cap.release()
    done = bool(E.judge["success"])
    b = compose("Scored by the simulator: " + ("DONE" if done else "NOT DONE"), TASKS[E.task][2](E.judge), (120, 220, 140) if done else (240, 110, 110))
    for _ in range(int(2.5 * FPS)):
        out.write(b)


class Out:
    def __init__(self, path):
        self.p = subprocess.Popen([imageio_ffmpeg.get_ffmpeg_exe(), "-y", "-loglevel", "error", "-f", "rawvideo", "-pix_fmt", "bgr24",
                                   "-s", f"{W}x{H}", "-r", str(FPS), "-i", "-", "-c:v", "libx264", "-preset", "slow", "-crf", "25",
                                   "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(path)], stdin=subprocess.PIPE)
        self.n = 0

    def write(self, b):
        self.p.stdin.write(b)
        self.n += 1

    def close(self):
        self.p.stdin.close()
        return self.p.wait()


def main():
    a = [x for x in sys.argv[1:] if not x.startswith("--")]
    only = int(sys.argv[sys.argv.index("--only") + 1]) if "--only" in sys.argv else None
    path = Path(a[0]) if a else DATA / "summary_video" / "six_primitives_fable_and_local.mp4"
    path.parent.mkdir(parents=True, exist_ok=True)
    out = Out(path)
    WHITE, GREY = (240, 240, 240), (170, 176, 186)
    if only is None:
        card([("Six two-arm lab primitives", 44, True, 22, WHITE),
              ("Each one twice, on different layouts:", 26, False, 14, GREY),
              ("1.  Fable 5.2 driving both arms itself", 26, True, 8, PURPLE),
              ("2.  The local model (Qwen3-VL-4B + LoRA, on this PC) with its recipe, no Fable call", 26, True, 26, GREEN),
              ("Then one episode where the recipe stopped and Fable took over.", 22, False, 26, ORANGE),
              ("Simulation. Wrist cameras only (colour + depth). Sped up 8x (the tube 4x).", 20, False, 0, GREY)], 6, out)
    for i, task in enumerate(ORDER):
        if only is not None and i != only:
            continue
        fe, where, tok, le = PICK[task]
        card([(f"Primitive {i + 1} of 6", 24, False, 14, GREY), (TASKS[task][0], 44, True, 18, WHITE), (TASKS[task][1], 24, False, 0, GREY)], 2.5, out)
        note = "  \u00b7  replay of Fable's recorded commands" if where == "_replays" else ""
        clip(Episode(task, fe, where), f"{i + 1}/6", "fable", tok, out, note)
        clip(Episode(task, le, "episodes"), f"{i + 1}/6", "local", 0, out)
        print(task, "done", out.n, "frames", flush=True)
    if only is None:
        t, e, tok = TAKEOVER
        card([("When the local model's recipe stops", 40, True, 18, WHITE),
              ("The recipe checks its own work. When a check fails it stops and Fable 5.2 finishes the episode.", 22, False, 10, GREY),
              ("Here: the incubator, layout seed 52. The jaws closed off-centre on the latch knob.", 22, False, 0, GREY)], 5, out)
        clip(Episode(t, e, "episodes"), "Takeover", "takeover", tok, out)
        card([("Counts over 36 fresh layouts (six per primitive)", 34, True, 22, WHITE),
              ("29 finished by the local model and its recipe alone", 26, True, 10, GREEN),
              ("5 finished after a Fable takeover", 26, True, 10, ORANGE),
              ("2 not finished (both: tilting the flask)", 26, True, 26, (240, 110, 110)),
              ("Fable tokens per finished episode: about 233,000 when Fable drives alone, about 36,000 with the local model and Fable as fallback.", 19, False, 0, GREY)], 7, out)
    rc = out.close()
    print("ffmpeg exit", rc, "|", out.n, "frames,", round(out.n / FPS, 1), "s ->", path, round(path.stat().st_size / 1e6, 1), "MB")


if __name__ == "__main__":
    main()
