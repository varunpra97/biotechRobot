"""The local driver, kept loaded on the GPU and answering over the network (GPU computer).

    ../../../.venv-vlm/Scripts/python.exe server.py --model <model folder> [--host 0.0.0.0] [--port 8770]
                                                    [--episodes <folder for uploads>]

GET  /health                 -> model name, tasks, rate, chunk, limits, calls, GPU memory
POST /act   {"rgb": jpg as base64, "depth": 16-bit png as base64 or null, "depth_scale": m per unit,
             "q": [7 deg], "task": text}
     -> {"actions": [[7 deg] x chunk], "rate_hz", "spread_deg", "unfamiliar", "trusted", "why", "ms"}
PUT  /episode_tar/<name>     a whole recorded episode as one plain tar (what client.upload_episode sends)
PUT  /episode/<name>/<file>  one file of a recorded episode; both only with --episodes
/pipe/...                    messages and files to and from the robot's computer; only with --pipe (see pipe.py)

Without --model the server only takes uploads (before the first model exists).

Who may call: with --host 127.0.0.1 (the default) only this computer. With --host 0.0.0.0 the robot's
computer can connect too, if Windows' firewall allows the port; then give --allow-ip <its address> so that
nothing else on the network is answered. Anything but /health also needs the header
X-Token: <the text in the token file> (made on first start beside the model folders, policy_token.txt,
kept out of git), unless --no-token is given together with --allow-ip.
"""
from __future__ import annotations

import argparse
import hmac
import json
import secrets
import sys
import tarfile
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
import episodes as E
import pipe
import policyio as pio

MAX_BODY = 32 * 2 ** 20
MAX_TAR = 16 * 2 ** 30


def token_at(path):
    path = Path(path)
    if not path.exists():
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(secrets.token_urlsafe(24))
    return path.read_text().strip()


def make_handler(policy, token, upload_root, state, allow_ips=(), pipe_dir=None):
    lock = threading.Lock()

    class H(BaseHTTPRequestHandler):
        protocol_version = "HTTP/1.1"
        disable_nagle_algorithm = True            # answers leave at once; the connection stays open between calls

        def log_message(self, fmt, *a):
            quiet = a and str(a[1]) == "200" and (self.command == "PUT" or (self.command == "POST" and self.path == "/act"))
            if not quiet:          # one line per call; uploads and model answers stay quiet (a summary every 100 answers)
                print(time.strftime("%H:%M:%S"), self.client_address[0], fmt % a, flush=True)

        def _send(self, code, obj):
            b = json.dumps(obj).encode()
            self.send_response(code)
            self.send_header("Content-Type", "application/json")
            self.send_header("Content-Length", str(len(b)))
            self.end_headers()
            self.wfile.write(b)

        def _body(self):
            n = int(self.headers.get("Content-Length") or 0)
            if n <= 0 or n > MAX_BODY:
                raise ValueError(f"body of {n} bytes not accepted")
            return self.rfile.read(n)

        def _allowed(self):
            if token is None or hmac.compare_digest(self.headers.get("X-Token") or "", token):
                return True
            self.close_connection = True          # the unread body must not be taken for a next request
            self._send(401, {"error": "missing or wrong X-Token"})
            return False

        def parse_request(self):
            ok = super().parse_request()
            if ok and allow_ips and self.client_address[0] not in allow_ips:
                self.close_connection = True
                self._send(403, {"error": "this address is not on the server's --allow-ip list"})
                return False
            return ok

        def _pipe(self, method):
            """True if this was a /pipe/ request (and it has been answered)."""
            if not self.path.startswith("/pipe/"):
                return False
            if pipe_dir is None:
                self.close_connection = True
                self._send(404, {"error": "the pipe is off (start the server with --pipe <folder>)"})
            elif self._allowed():
                try:
                    pipe.handle(self, pipe_dir, method)
                except (KeyError, ValueError, TypeError) as e:
                    self.close_connection = True
                    self._send(400, {"error": f"bad pipe request: {e}"})
            return True

        def do_GET(self):
            if self._pipe("GET"):
                return
            if self.path != "/health":
                return self._send(404, {"error": "unknown path"})
            out = {"ok": True, "calls": state["calls"], "uploads": bool(upload_root), "model": None}
            if policy:
                import torch
                out.update(model=policy.name, tasks=policy.tasks, rate_hz=policy.info["rate_hz"],
                           chunk=policy.net.chunk, limits=policy.limits, camera=policy.info["camera"],
                           img_hw=list(policy.hw), small_rgb=bool(policy.info.get("wire", {}).get("small_rgb")),
                           trained=policy.info["trained"],
                           gpu_mb=int(torch.cuda.max_memory_allocated() / 2 ** 20) if torch.cuda.is_available() else 0)
            self._send(200, out)

        def do_POST(self):
            if self._pipe("POST"):
                return
            if not self._allowed():
                return
            if self.path != "/act":
                self.close_connection = True
                return self._send(404, {"error": "unknown path"})
            try:
                req = json.loads(self._body())
                if policy is None:
                    return self._send(503, {"error": "no model is loaded on the GPU computer yet"})
                t0 = time.perf_counter()
                rgb = pio.from_b64(req["rgb"])
                depth = pio.from_b64(req["depth"], depth=True) if req.get("depth") else None
                q = [float(v) for v in req["q"]]
                if len(q) != 7:
                    raise ValueError("q must hold 7 angles")
                t1 = time.perf_counter()
                with lock:
                    t2 = time.perf_counter()
                    r = policy.act(rgb, depth, float(req.get("depth_scale", 1e-4)), q, req["task"])
                    state["calls"] += 1
                t3 = time.perf_counter()
                state.setdefault("ms", []).append(1000 * (t3 - t0))
                if len(state["ms"]) >= 100:
                    ms, state["ms"] = sorted(state["ms"]), []
                    print(time.strftime("%H:%M:%S"), self.client_address[0], f"100 answers (total {state['calls']}), this computer's "
                          f"time per answer: median {ms[50]:.1f} ms, worst {ms[-1]:.1f} ms", flush=True)
                r["actions"] = [[round(float(v), 3) for v in row] for row in r["actions"]]
                r.update(rate_hz=policy.info["rate_hz"], ms=round(1000 * (time.perf_counter() - t0), 1), model=policy.name,
                         unpack_ms=round(1000 * (t1 - t0), 1), wait_ms=round(1000 * (t2 - t1), 1), model_ms=round(1000 * (t3 - t2), 1))
                self._send(200, r)
            except (KeyError, ValueError, TypeError) as e:
                self._send(400, {"error": str(e)})

        def do_PUT(self):
            if self._pipe("PUT"):
                return
            if not self._allowed():
                return
            if self.path.startswith("/episode_tar/"):
                return self._episode_tar(self.path.split("/", 2)[2])
            parts = self.path.split("/", 3)                       # '', 'episode', name, file
            if upload_root is None or len(parts) != 4 or parts[1] != "episode" \
                    or not E.NAME_OK.match(parts[2]) or not E.FILE_OK.match(parts[3]):
                self.close_connection = True
                return self._send(404, {"error": "uploads are off, or the path is not an episode file"})
            try:
                data = self._body()
            except ValueError as e:
                self.close_connection = True
                return self._send(400, {"error": str(e)})
            dest = Path(upload_root) / parts[2] / parts[3]
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(data)
            if parts[3] == "meta.json":
                print(time.strftime("%H:%M:%S"), self.client_address[0], "episode upload started:", parts[2], flush=True)
            self._send(200, {"saved": f"{parts[2]}/{parts[3]}", "bytes": len(data)})

        def _episode_tar(self, name):
            """A whole episode as one plain tar. Only the episode's own file names are taken out of it."""
            n = int(self.headers.get("Content-Length") or 0)
            if upload_root is None or not E.NAME_OK.match(name) or not 0 < n <= MAX_TAR:
                self.close_connection = True
                return self._send(404, {"error": "uploads are off, the name is not an episode name, or the archive is empty or over 16 GB"})
            root = Path(upload_root)
            root.mkdir(parents=True, exist_ok=True)
            part, left = root / (name + ".tar.part"), n
            with open(part, "wb") as f:
                while left:
                    chunk = self.rfile.read(min(left, 2 ** 20))
                    if not chunk:
                        break
                    f.write(chunk)
                    left -= len(chunk)
            try:
                if left:
                    self.close_connection = True
                    return self._send(400, {"error": "the connection ended before the whole archive came"})
                files = size = 0
                skipped = []
                with tarfile.open(part, "r:") as tar:
                    for m in tar:
                        if not m.isfile() or not E.FILE_OK.match(m.name):
                            skipped.append(m.name)
                            continue
                        dest = root / name / m.name
                        dest.parent.mkdir(parents=True, exist_ok=True)
                        with tar.extractfile(m) as src, open(dest, "wb") as out:
                            while True:
                                chunk = src.read(2 ** 20)
                                if not chunk:
                                    break
                                out.write(chunk)
                        files, size = files + 1, size + m.size
                print(time.strftime("%H:%M:%S"), self.client_address[0], f"episode {name}: {files} files, {size / 2 ** 20:.1f} MB", flush=True)
                self._send(200, {"episode": name, "files": files, "bytes": size, "skipped": skipped[:20]})
            except tarfile.TarError as e:
                self._send(400, {"error": f"not a readable tar archive: {e}"})
            finally:
                part.unlink(missing_ok=True)

    return H


def main():
    here = Path(__file__).resolve()
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default=None)
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8770)
    ap.add_argument("--episodes", default=None, help="folder where uploaded episodes are stored")
    ap.add_argument("--token-file", default=str(here.parents[4] / "models" / "policy_token.txt"))
    ap.add_argument("--pipe", default=None, help="folder for the message and file pipe to the robot's computer (see pipe.py)")
    ap.add_argument("--allow-ip", action="append", default=[], help="answer only this address (repeatable); 127.0.0.1 is always allowed")
    ap.add_argument("--no-token", action="store_true", help="do not ask for X-Token; only together with --allow-ip")
    a = ap.parse_args()
    if a.no_token and not a.allow_ip and a.host != "127.0.0.1":
        sys.exit("--no-token on a network address needs --allow-ip")
    token = None if a.no_token else token_at(a.token_file)
    allow = tuple(a.allow_ip + ["127.0.0.1"]) if a.allow_ip else ()
    policy = None
    if a.model:
        from model import Policy
        policy = Policy(a.model)
        import numpy as np
        cam = policy.info["camera"]
        blank = np.zeros((cam["height"], cam["width"], 3), np.uint8)
        policy.act(blank, None, 1e-4, policy.info["stats"]["mean"], policy.tasks[0])          # first call is slow: do it now
    srv = ThreadingHTTPServer((a.host, a.port), make_handler(policy, token, a.episodes, {"calls": 0}, allow, a.pipe))
    print(f"POLICY SERVER READY on {a.host}:{a.port}  model {policy.name if policy else 'none (uploads only)'}  "
          f"{'no token' if a.no_token else 'token file ' + a.token_file}  allowed: {', '.join(allow) or 'any address'}", flush=True)
    srv.serve_forever()


if __name__ == "__main__":
    main()
