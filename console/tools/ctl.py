"""Unattended control of the sim and policy servers (the same actions as the console's buttons).

    .venv/bin/python tools/ctl.py reload-sim turning_on_radio      # restart the sim server with this scene, wait until idle
    .venv/bin/python tools/ctl.py switch-policy comet_pt50         # stop every policy server, start this one, wait until ready
    .venv/bin/python tools/ctl.py check-start smoke                # did the newest run labelled "smoke · ..." run its start script?

Exit code 0 on success, 1 otherwise, so a shell pipeline can stop on failure.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import requests

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from pm import config as C  # noqa: E402
from pm import services  # noqa: E402


def log(msg):
    print(time.strftime("%Y-%m-%d %H:%M:%S ") + msg, flush=True)


def sim_status():
    try:
        return requests.get(f"{C.SIM_URL}/status", timeout=5).json()
    except (requests.RequestException, ValueError):
        return None


def reload_sim(scene, index=0, full=False):
    pol = services.policy_status()
    label = C.POLICIES.get(pol.get("key") or "", {}).get("label", "official serve_b1k" if pol["running"] else "")
    log(f"reload sim server: {scene} index {index}")
    services.request_scene(scene, index, label, full)
    t0 = time.time()
    while services.procs()["sim"]:
        if time.time() - t0 > 300:
            log("old sim server did not exit in 5 min; killing it")
            services.kill_sim()
            time.sleep(10)
            break
        time.sleep(3)
    rc, out = services.start_pending()
    if rc != 0:
        # an open Live page finishes a pending scene change by itself: then the new server is already starting
        time.sleep(5)
        if services.procs()["sim"] or (sim_status() or {}).get("info", {}).get("task") == scene:
            log(f"the sim server was started elsewhere (an open Live page); waiting for it ({out})")
        else:
            log(f"start failed: {out}")
            return 1
    t0 = time.time()
    while time.time() - t0 < 1500:
        time.sleep(10)
        s = sim_status()
        if s and s["state"] == "idle" and s.get("info", {}).get("task") == scene:
            log(f"sim server ready in {(time.time() - t0) / 60:.1f} min; task objects: {s['info'].get('task_objects')}")
            return 0
    log("sim server not ready after 25 min")
    return 1


def switch_policy(key):
    log(f"switch policy server to {key}")
    services.stop_policy()
    t0 = time.time()
    while services.procs()["policy"]:
        if time.time() - t0 > 90:
            services.dexec(f"pkill -KILL -f '{C.PAT_POLICY}' || true")
            time.sleep(5)
            break
        time.sleep(3)
    rc, out = services.start_policy(key)
    if rc != 0:
        log(f"start failed: {out}")
        return 1
    t0 = time.time()
    while time.time() - t0 < 900:
        time.sleep(10)
        pol = services.policy_status()
        if pol["ready"] and pol.get("key") == key:
            log(f"policy server {key} ready in {(time.time() - t0) / 60:.1f} min")
            return 0
    log("policy server not ready after 15 min (see outputs/console/logs/policy_server.log)")
    return 1


def check_start(prefix):
    recs = []
    for p in (C.CONSOLE_OUT / "runs").glob("*/run.json"):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        if rec.get("label", "").startswith(f"{prefix} · "):
            recs.append(rec)
    if not recs:
        log(f"no run labelled {prefix} · ...")
        return 1
    rec = max(recs, key=lambda r: r.get("started", ""))
    start = rec.get("start") or {}
    events = [e["event"] for e in start.get("events", [])]
    log(f"{rec['run_id']}: state {rec.get('state')}, start {start.get('mode')}/{start.get('memory')}, events {events}, "
        f"answer {start.get('answer')}, trace {'yes' if rec.get('trace_summary') else 'NO'}, "
        f"errors {rec.get('start_error') or rec.get('trace_error')}")  # fmt: skip
    mode, mem = start.get("mode"), start.get("memory")
    want = {"handover"} | ({"teleport"} if mode in ("face", "away", "look_away") else set())
    if mode == "look_away":
        want |= {"turn_away", "turned", "memory_query"} | ({"recovered"} if mem in ("M4", "M5") else set())
    if mode == "tour":
        want |= {"tour_plan", "tour_room", "start_room", "memory_query"}
        want |= {"path", "arrived", "recovered"} if mem in ("M4", "M5") else set()
    missing = want - set(events)
    if missing or not rec.get("trace_summary"):
        log(f"CHECK FAILED: missing {sorted(missing)}")
        return 1
    log("check passed")
    return 0


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("reload-sim")
    a.add_argument("scene")
    a.add_argument("--index", type=int, default=0)
    a.add_argument("--full-scene", action="store_true")
    b = sub.add_parser("switch-policy")
    b.add_argument("key", choices=list(C.POLICIES))
    c = sub.add_parser("check-start")
    c.add_argument("prefix")
    args = ap.parse_args()
    if args.cmd == "reload-sim":
        sys.exit(reload_sim(args.scene, args.index, args.full_scene))
    if args.cmd == "switch-policy":
        sys.exit(switch_policy(args.key))
    sys.exit(check_start(args.prefix))


if __name__ == "__main__":
    main()
