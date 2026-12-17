"""A two-way pipe between the GPU computer (PC) and the robot's computer (MacBook): text messages and files.

The PC's server.py carries it (start it with --pipe <folder>), so only the PC listens and only the one port
is open. The MacBook always makes the connection; to receive, it asks and the PC holds the question open
until there is something to say (up to 50 s). Python's standard library only, on both sides.

On the MacBook (PC = http://ADDRESS:8770):

    python pipe.py send  PC "text of the message"       # or: python pipe.py send PC - < file.txt
    python pipe.py wait  PC                              # prints new messages from the PC and exits; waits until one comes
    python pipe.py put   PC path/to/file [name]          # file to the PC
    python pipe.py list  PC                              # files the PC has put out for the MacBook
    python pipe.py get   PC name [path]                  # fetch one of them

On the PC (FOLDER = the --pipe folder):

    python pipe.py pc-send FOLDER "text"                 # or - for stdin
    python pipe.py pc-wait FOLDER                        # prints new messages from the MacBook and exits; waits until one comes
    python pipe.py pc-put  FOLDER path [name]            # put a file out for the MacBook

`wait` and `pc-wait` end as soon as something arrives, so a program (or a Claude session) that started one in
the background is woken by its ending, reads the message, answers, and starts the next one.

What comes through the pipe is whatever the other side wrote. It carries no authority of its own.
"""
from __future__ import annotations

import json
import re
import shutil
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from urllib.parse import parse_qs, urlparse

NAME_OK = re.compile(r"^[A-Za-z0-9][A-Za-z0-9_.-]{0,100}$")
MAX_TEXT = 2 * 2 ** 20
MAX_FILE = 4 * 2 ** 30


# ---------------------------------------------------------------- the PC's folder

def _box(folder, which):
    d = Path(folder) / which
    d.mkdir(parents=True, exist_ok=True)
    return d


def put_message(folder, which, text, sender):
    """which: 'to_pc' or 'to_mac'. Returns the message's number."""
    d = _box(folder, which)
    for _ in range(100):
        n = max([int(p.stem) for p in d.glob("*.json")], default=0) + 1
        try:
            with open(d / f"{n:06d}.json", "x", encoding="utf-8") as f:
                json.dump({"id": n, "time": time.strftime("%Y-%m-%dT%H:%M:%S"), "from": sender, "text": text}, f)
            return n
        except FileExistsError:
            continue
    raise RuntimeError("could not number the message")


def messages_after(folder, which, after):
    out = []
    for p in sorted(_box(folder, which).glob("*.json")):
        if int(p.stem) > after:
            try:
                out.append(json.loads(p.read_text(encoding="utf-8")))
            except ValueError:
                pass                                  # still being written
    return out


# ---------------------------------------------------------------- inside server.py

def handle(h, folder, method):
    """Serve one /pipe/... request on BaseHTTPRequestHandler h. Returns False if the path is not the pipe's."""
    u = urlparse(h.path)
    parts = u.path.split("/")                         # '', 'pipe', what, [name]
    if len(parts) < 3 or parts[1] != "pipe":
        return False

    def send(code, obj):
        b = json.dumps(obj).encode()
        h.send_response(code)
        h.send_header("Content-Type", "application/json")
        h.send_header("Content-Length", str(len(b)))
        h.end_headers()
        h.wfile.write(b)

    what, name = parts[2], parts[3] if len(parts) == 4 else None
    length = int(h.headers.get("Content-Length") or 0)
    if method == "POST" and what == "msg" and name is None:
        if not 0 < length <= MAX_TEXT:
            h.close_connection = True
            return send(400, {"error": "message empty or over 2 MB; send big things as files"}) or True
        req = json.loads(h.rfile.read(length))
        n = put_message(folder, "to_pc", str(req["text"]), str(req.get("from", "mac"))[:80])
        print(time.strftime("%H:%M:%S"), h.client_address[0], f"pipe: message {n} for the PC", flush=True)
        return send(200, {"id": n}) or True
    if method == "GET" and what == "msg" and name is None:
        q = parse_qs(u.query)
        after, wait = int(q.get("after", ["0"])[0]), min(50.0, float(q.get("wait", ["0"])[0]))
        end = time.monotonic() + wait
        while True:
            msgs = messages_after(folder, "to_mac", after)
            if msgs or time.monotonic() >= end:
                return send(200, {"messages": msgs}) or True
            time.sleep(0.5)
    if method == "PUT" and what == "file" and name and NAME_OK.match(name):
        if not 0 < length <= MAX_FILE:
            h.close_connection = True
            return send(400, {"error": "file empty or over 4 GB"}) or True
        dest = _box(folder, "files_from_mac") / name
        tmp, left = dest.with_name(dest.name + ".part"), length
        with open(tmp, "wb") as f:
            while left:
                chunk = h.rfile.read(min(left, 2 ** 20))
                if not chunk:
                    break
                f.write(chunk)
                left -= len(chunk)
        if left:
            tmp.unlink(missing_ok=True)
            h.close_connection = True
            return send(400, {"error": "the connection ended before the whole file came"}) or True
        tmp.replace(dest)
        print(time.strftime("%H:%M:%S"), h.client_address[0], f"pipe: file {name} ({length} bytes) from the MacBook", flush=True)
        return send(200, {"saved": name, "bytes": length}) or True
    if method == "GET" and what == "files" and name is None:
        d = _box(folder, "files_to_mac")
        return send(200, {"files": [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(d.iterdir()) if p.is_file()]}) or True
    if method == "GET" and what == "file" and name and NAME_OK.match(name):
        p = _box(folder, "files_to_mac") / name
        if not p.is_file():
            return send(404, {"error": f"no file {name} for the MacBook"}) or True
        h.send_response(200)
        h.send_header("Content-Type", "application/octet-stream")
        h.send_header("Content-Length", str(p.stat().st_size))
        h.end_headers()
        with open(p, "rb") as f:
            shutil.copyfileobj(f, h.wfile, 2 ** 20)
        return True
    h.close_connection = True
    send(404, {"error": "not a pipe path"})
    return True


# ---------------------------------------------------------------- the MacBook's side

def _http(method, url, data=None, timeout=60):
    req = urllib.request.Request(url, data=data, method=method)
    if data is not None:
        req.add_header("Content-Type", "application/octet-stream")
    try:
        with urllib.request.urlopen(req, timeout=timeout) as r:
            return r.read()
    except urllib.error.HTTPError as e:
        sys.exit(f"the PC answered {e.code}: {e.read().decode(errors='replace')}")
    except (urllib.error.URLError, OSError) as e:
        sys.exit(f"the PC at {url.split('/pipe')[0]} is not reachable: {e}")


def _state(pc):
    p = Path.home() / ".robot_pipe_state.json"
    try:
        return p, json.loads(p.read_text()).get(pc, 0)
    except (OSError, ValueError):
        return p, 0


def mac_wait(pc, once=False):
    p, after = _state(pc)
    while True:
        msgs = json.loads(_http("GET", f"{pc}/pipe/msg?after={after}&wait={0 if once else 50}", timeout=70))["messages"]
        if msgs:
            for m in msgs:
                print(f"--- message {m['id']} from {m['from']} at {m['time']} ---\n{m['text']}\n")
            try:
                allp = json.loads(p.read_text())
            except (OSError, ValueError):
                allp = {}
            allp[pc] = msgs[-1]["id"]
            p.write_text(json.dumps(allp))
            return
        if once:
            print("no new message")
            return


def pc_wait(folder, once=False):
    seen_file = Path(folder) / "pc_seen.txt"
    seen = int(seen_file.read_text()) if seen_file.exists() else 0
    while True:
        msgs = messages_after(folder, "to_pc", seen)
        if msgs:
            for m in msgs:
                print(f"--- message {m['id']} from {m['from']} at {m['time']} ---\n{m['text']}\n")
            seen_file.write_text(str(msgs[-1]["id"]))
            return
        if once:
            print("no new message")
            return
        time.sleep(1.0)


def main():
    for stream in (sys.stdout, sys.stdin):
        stream.reconfigure(encoding="utf-8", errors="replace")
    a = sys.argv[1:]
    if len(a) < 2:
        sys.exit(__doc__)
    cmd, where, rest = a[0], a[1].rstrip("/"), a[2:]
    text = lambda: sys.stdin.read() if rest[0] == "-" else " ".join(rest)
    if cmd == "send":
        r = json.loads(_http("POST", f"{where}/pipe/msg", json.dumps({"text": text(), "from": "mac"}).encode()))
        print("sent as message", r["id"])
    elif cmd in ("wait", "check"):
        mac_wait(where, once=cmd == "check")
    elif cmd == "put":
        path = Path(rest[0])
        name = rest[1] if len(rest) > 1 else path.name
        with open(path, "rb") as f:
            req = urllib.request.Request(f"{where}/pipe/file/{name}", data=f, method="PUT")
            req.add_header("Content-Length", str(path.stat().st_size))
            req.add_header("Content-Type", "application/octet-stream")
            try:
                with urllib.request.urlopen(req, timeout=600) as r:
                    print(r.read().decode())
            except urllib.error.HTTPError as e:
                sys.exit(f"the PC answered {e.code}: {e.read().decode(errors='replace')}")
            except (urllib.error.URLError, OSError) as e:
                sys.exit(f"the PC is not reachable: {e}")
    elif cmd == "list":
        for f in json.loads(_http("GET", f"{where}/pipe/files"))["files"]:
            print(f"{f['bytes']:>12}  {f['name']}")
    elif cmd == "get":
        dest = Path(rest[1] if len(rest) > 1 else rest[0])
        dest.write_bytes(_http("GET", f"{where}/pipe/file/{rest[0]}", timeout=600))
        print("saved", dest, dest.stat().st_size, "bytes")
    elif cmd == "pc-send":
        print("queued as message", put_message(where, "to_mac", text(), "pc"))
    elif cmd in ("pc-wait", "pc-check"):
        pc_wait(where, once=cmd == "pc-check")
    elif cmd == "pc-put":
        src = Path(rest[0])
        name = rest[1] if len(rest) > 1 else src.name
        if not NAME_OK.match(name):
            sys.exit("file name: letters, digits, _ . - only")
        shutil.copyfile(src, _box(where, "files_to_mac") / name)
        print("put out for the MacBook:", name)
    else:
        sys.exit(__doc__)


if __name__ == "__main__":
    main()
