"""The small model, kept loaded on the GPU beside the simulator, answering "where is this in the picture" over localhost.

    ../.venv-vlm/Scripts/python.exe fable_lab/onecam/vlm_server.py [--adapter <lora dir>] [--port 8763] [--bits 4]

POST /point  {"image": path, "task": "usb" | "tube", "features": [names], "box": [x0, y0, x1, y1] or null}
   -> {"points": {name: [u, v] or null}, "raw": text, "secs": s, "adapter": name}
GET /health  -> {"ok": true, "adapter": name, "vram_mb": n, "calls": n}
"""
from __future__ import annotations

import argparse
import json
import time
from http.server import BaseHTTPRequestHandler, HTTPServer
from pathlib import Path

import cv2
import torch
from transformers import AutoModelForImageTextToText, AutoProcessor, BitsAndBytesConfig

import vlmio

ROOT = Path(__file__).resolve().parents[3]
MODEL_DIR = ROOT / "models" / "Qwen3-VL-4B-Instruct"

ap = argparse.ArgumentParser()
ap.add_argument("--adapter", default=None)
ap.add_argument("--port", type=int, default=8763)
ap.add_argument("--bits", type=int, default=4)
args = ap.parse_args()


def load(adapter=None, bits=4, train=False):
    q = BitsAndBytesConfig(load_in_4bit=True, bnb_4bit_quant_type="nf4", bnb_4bit_compute_dtype=torch.bfloat16, bnb_4bit_use_double_quant=True) if bits == 4 else None
    model = AutoModelForImageTextToText.from_pretrained(str(MODEL_DIR), quantization_config=q, torch_dtype=torch.bfloat16, device_map={"": 0})
    proc = AutoProcessor.from_pretrained(str(MODEL_DIR))
    if adapter:
        from peft import PeftModel
        model = PeftModel.from_pretrained(model, adapter)
    if not train:
        model.eval()
    return model, proc


def build_inputs(proc, pil, text, answer=None):
    msgs = [{"role": "user", "content": [{"type": "image"}, {"type": "text", "text": text}]}]
    chat = proc.apply_chat_template(msgs, add_generation_prompt=True, tokenize=False)
    if answer is not None:
        chat = chat + answer + "<|im_end|>"
    px = vlmio.IN_W * vlmio.IN_H
    return proc(text=[chat], images=[pil], return_tensors="pt", min_pixels=px, max_pixels=px), chat


def main():
    model, proc = load(args.adapter, args.bits)
    calls = [0]

    class H(BaseHTTPRequestHandler):
        def log_message(self, *a):
            pass

        def _send(self, obj):
            b = json.dumps(obj).encode()
            self.send_response(200)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def do_GET(self):
            self._send({"ok": True, "adapter": args.adapter, "vram_mb": int(torch.cuda.max_memory_allocated() / 2 ** 20), "calls": calls[0]})

        def do_POST(self):
            req = json.loads(self.rfile.read(int(self.headers["Content-Length"])))
            t0 = time.time()
            img = cv2.imread(req["image"])
            pil, box = vlmio.shown(img, req.get("box"))
            names = req["features"]
            inputs, _ = build_inputs(proc, pil, vlmio.prompt(req["task"], names))
            inputs = {k: v.to(model.device) for k, v in inputs.items()}
            with torch.no_grad():
                out = model.generate(**inputs, max_new_tokens=160, do_sample=False)
            text = proc.batch_decode(out[:, inputs["input_ids"].shape[1]:], skip_special_tokens=True)[0]
            pts, ok = vlmio.parse(text, box, names)
            calls[0] += 1
            self._send({"points": pts, "raw": text, "parsed": ok, "secs": round(time.time() - t0, 2), "adapter": args.adapter, "box": list(box)})

    print("VLM READY", args.adapter, "picture tokens for", vlmio.IN_W, "x", vlmio.IN_H, flush=True)
    HTTPServer(("127.0.0.1", args.port), H).serve_forever()


if __name__ == "__main__":
    main()
