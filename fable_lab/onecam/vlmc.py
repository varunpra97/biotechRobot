"""Client for vlm_server.py."""
import json
import urllib.request


def point(image, task, features, box=None, port=8763):
    req = urllib.request.Request(f"http://127.0.0.1:{port}/point", data=json.dumps({"image": str(image), "task": task, "features": list(features), "box": box}).encode(),
                                 headers={"Content-Type": "application/json"})
    with urllib.request.urlopen(req, timeout=300) as r:
        return json.loads(r.read())


def health(port=8763):
    with urllib.request.urlopen(f"http://127.0.0.1:{port}/health", timeout=10) as r:
        return json.loads(r.read())
