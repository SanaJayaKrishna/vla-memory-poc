"""Client for the sim server (container/sim_server.py) on 127.0.0.1:8600."""

import requests

from . import config as C


def status():
    try:
        r = requests.get(f"{C.SIM_URL}/status", timeout=1.5)
        return r.json() if r.ok else None
    except (requests.RequestException, ValueError):
        return None


def frame(name):
    try:
        r = requests.get(f"{C.SIM_URL}/frame/{name}.jpg", timeout=1.5)
        return r.content if r.ok else None
    except requests.RequestException:
        return None


def post(path, payload=None):
    """Returns (ok, message)."""
    try:
        r = requests.post(f"{C.SIM_URL}{path}", json=payload or {}, timeout=5)
        data = r.json() if r.headers.get("Content-Type", "").startswith("application/json") else {}
        return r.ok, data.get("error") or "ok"
    except requests.RequestException as e:
        return False, str(e)
