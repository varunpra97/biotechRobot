"""Teach the small model to point: LoRA on Qwen3-VL-4B (4-bit), from labelled wrist pictures of both tasks.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/train_lora.py --out <adapter dir> --train usb/fable_0[12] tube/fable_0[12] --val usb/fable_03 tube/fable_03
    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/train_lora.py --eval-only [--adapter <dir>] --val usb/fable_03

Folders are given as <task>/<episode glob> under data/onecam/<task>/episodes; each holds labels_all.json (labels.py).
A sample is one colour picture (whole, or a random enlarged part of it) with the question a recipe asks and the answer as
JSON in thousandths of the shown picture. Only the answer is trained on. --eval-only prints the pointing error in
pixels of the full picture against the labels, for the base model or an adapter.
"""
from __future__ import annotations

import argparse
import json
import random
import sys
import time
from pathlib import Path

import cv2
import numpy as np
import torch

import ctl
import vlmio

ap = argparse.ArgumentParser()
ap.add_argument("--out", default=None)
ap.add_argument("--adapter", default=None)
ap.add_argument("--train", nargs="*", default=[])
ap.add_argument("--val", nargs="*", default=[])
ap.add_argument("--epochs", type=float, default=3.0)
ap.add_argument("--crops", type=int, default=2, help="enlarged parts per picture per epoch, besides the whole picture")
ap.add_argument("--lr", type=float, default=1e-4)
ap.add_argument("--accum", type=int, default=8)
ap.add_argument("--eval-only", action="store_true")
ap.add_argument("--max-val", type=int, default=60)
args = ap.parse_args()

sys.argv = sys.argv[:1]                      # vlm_server parses its own arguments on import
import vlm_server  # noqa: E402

def questions(task, lab):
    """Which names a picture's question may ask about: every name the picture has a label (or a 'not visible') for."""
    return [n for n in vlmio.tasks()[task]["features"] if n in lab]


def pictures(patterns):
    out = []
    for pat in patterns:
        if pat.startswith("twoarm:"):                                  # "twoarm:<task folder>/<glob>[+]": data/twoarm, labels5.py's format
            sub, glob = pat[7:].split("/", 1)
            seen_only, glob = glob.endswith("+"), glob.rstrip("+")
            for D in sorted((ctl.ROOT / "data" / "twoarm" / sub / "episodes").glob(glob)):
                f = D / "labels_all.json"
                if not f.exists():
                    continue
                for q in json.loads(f.read_text())["pictures"]:
                    lab = {n: (tuple(v) if v else None) for n, v in q["lab"].items()}
                    if lab and not (seen_only and not any(v is not None for v in lab.values())):
                        out.append({"img": str(D / q["img"]), "lab": lab, "task": "twoarm", "dir": D.name, "key": q["img"]})
            continue
        task, glob = pat.split("/", 1)
        seen_only = glob.endswith("+")                                 # "<task>/<glob>+": only the pictures with something in view
        glob = glob.rstrip("+")                                        # (a pattern may be given more than once to weigh it up)
        for D in sorted(ctl.episodes(task).glob(glob)):
            f = D / "labels_all.json"
            if not f.exists():
                continue
            for k, lab in json.loads(f.read_text())["labels"].items():
                lab = {n: (tuple(p) if p else None) for n, p in lab.items()}
                if lab and not (seen_only and not any(v is not None for v in lab.values())):
                    out.append({"img": str(D / f"obs_{int(k):04d}_W.png"), "lab": lab, "task": task, "dir": D.name, "key": k})
    return out


def sample(pic, rng, crop):
    """(picture shown, question names, answer text, box)."""
    img = cv2.imread(pic["img"])
    h, w = img.shape[:2]
    allowed = questions(pic["task"], pic["lab"])
    names = allowed if rng.random() < 0.5 or len(allowed) < 3 else sorted(rng.sample(allowed, rng.randint(2, len(allowed))), key=allowed.index)
    box = (0, 0, w, h)
    seen = [p for p in pic["lab"].values() if p is not None]
    if crop and seen:
        z = rng.uniform(1.5, 3.2)
        cw, ch = w / z, h / z
        cx, cy = rng.choice(seen)
        x0 = min(max(0, cx - cw * rng.uniform(0.2, 0.8)), w - cw)
        y0 = min(max(0, cy - ch * rng.uniform(0.2, 0.8)), h - ch)
        box = (x0, y0, x0 + cw, y0 + ch)
    pil, box = vlmio.shown(img, box)
    return pil, names, vlmio.answer(pic["lab"], box, names), box


def evaluate(model, proc, pics, tag):
    model.eval()
    err = {}
    miss = false_pos = n_null = 0
    t0 = time.time()
    for pic in pics:
        names = questions(pic["task"], pic["lab"])
        pil, box = vlmio.shown(cv2.imread(pic["img"]))
        inputs, _ = vlm_server.build_inputs(proc, pil, vlmio.prompt(pic["task"], names))
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        with torch.no_grad():
            out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
        pts, ok = vlmio.parse(proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0], box, names)
        for n in names:
            truth, got = pic["lab"].get(n), pts.get(n)
            if truth is None:
                n_null += 1
                false_pos += got is not None
            elif got is None:
                miss += 1
            else:
                err.setdefault(n, []).append(float(np.hypot(got[0] - truth[0], got[1] - truth[1])))
    res = {"tag": tag, "pictures": len(pics), "secs_per_picture": round((time.time() - t0) / max(1, len(pics)), 2),
           "median_px": {n: round(float(np.median(v)), 1) for n, v in err.items()}, "p90_px": {n: round(float(np.percentile(v, 90)), 1) for n, v in err.items()},
           "within_15px": {n: round(float(np.mean(np.array(v) < 15)), 2) for n, v in err.items()},
           "said_absent_when_present": miss, "said_present_when_absent": f"{false_pos}/{n_null}"}
    print("EVAL", json.dumps(res), flush=True)
    return res


def main():
    rng = random.Random(0)
    val = pictures(args.val)
    rng.shuffle(val)
    val = val[:args.max_val]
    if args.eval_only:
        model, proc = vlm_server.load(args.adapter)
        res = evaluate(model, proc, val, args.adapter or "base model")
        if args.out:
            Path(args.out).write_text(json.dumps(res, indent=1))
        return
    from peft import LoraConfig, get_peft_model, prepare_model_for_kbit_training
    model, proc = vlm_server.load(None, train=True)
    model = prepare_model_for_kbit_training(model, use_gradient_checkpointing=True)
    cfg = LoraConfig(r=16, lora_alpha=32, lora_dropout=0.05, target_modules=["q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"], task_type="CAUSAL_LM")
    model = get_peft_model(model, cfg)
    model.print_trainable_parameters()
    train = pictures(args.train)
    print("pictures: train", len(train), "val", len(val), flush=True)
    items = [(p, c) for p in train for c in [False] + [True] * args.crops]
    steps = int(len(items) * args.epochs)
    opt = torch.optim.AdamW([p for p in model.parameters() if p.requires_grad], lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / 20) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / max(1, steps // args.accum)))))
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    log = open(out / "train_log.jsonl", "a")
    model.train()
    t0, run = time.time(), []
    for step in range(steps):
        if step % len(items) == 0:
            rng.shuffle(items)
        pic, crop = items[step % len(items)]
        pil, names, ans, _ = sample(pic, rng, crop)
        q = vlmio.prompt(pic["task"], names)
        inputs, _ = vlm_server.build_inputs(proc, pil, q, answer=ans)
        n_prompt = vlm_server.build_inputs(proc, pil, q)[0]["input_ids"].shape[1]
        labels = inputs["input_ids"].clone()
        labels[:, :n_prompt] = -100
        inputs = {k: v.to(model.device) for k, v in inputs.items()}
        loss = model(**inputs, labels=labels.to(model.device)).loss
        (loss / args.accum).backward()
        run.append(float(loss))
        if (step + 1) % args.accum == 0:
            torch.nn.utils.clip_grad_norm_([p for p in model.parameters() if p.requires_grad], 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if (step + 1) % 8 == 0:
            torch.cuda.empty_cache()                 # questions of very different lengths leave the card's memory in pieces; on a full card Windows then spills into slow shared memory
        if (step + 1) % 40 == 0:
            rec = {"step": step + 1, "of": steps, "loss": round(float(np.mean(run[-40:])), 4), "min": round((time.time() - t0) / 60, 1), "vram_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20), "held_mb": int(torch.cuda.memory_reserved() / 2 ** 20)}
            print(json.dumps(rec), flush=True)
            log.write(json.dumps(rec) + "\n")
            log.flush()
    model.save_pretrained(str(out))
    res = evaluate(model, proc, val, str(out))
    (out / "val.json").write_text(json.dumps(res, indent=1))
    print("TRAIN DONE", out, flush=True)


if __name__ == "__main__":
    main()
