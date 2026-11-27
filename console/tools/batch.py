"""Run a list of Live episodes one after another through the sim server (127.0.0.1:8600).

    cd ~/pm_console
    .venv/bin/python tools/batch.py plans/step3d.json             # run (resumes: finished runs are skipped)
    .venv/bin/python tools/batch.py plans/step3d.json --dry-run   # list what would run

Plan file (JSON), one scene:
    {"name": "step3d", "scene": "turning_on_radio", "repeats": 2, "policy": "pi05_radio",
     "runs": [{"key": "official", "prompt": "Turn on the radio ..."}, ...]}
or several scenes (the batch loads each scene in turn, 3-5 min each):
    {"name": "step4", "repeats": 1, "policy": "comet_pt50",
     "stages": [{"scene": "turning_on_radio", "runs": [{"key": "radio_i0", "instance_index": 0}, ...]}, ...]}

Run fields: "key" (unique in the plan), "prompt" (default: the scene's official command), "instance_index"
(public_test 0-19, default: the loaded one), "instance_id" (a training instance by id, 0-299: the ones the human
demos were recorded on; overrides instance_index), "start" ({"mode": default|face|away|look_away|chain, "target": BDDL
name, "look_steps": 60, "memory": M0|M3|M4|M5|M6, "chain": {...}}, see container/pm_memory.py).
A stage may add "sim_extra" ({"objects": [...], "max_steps": N}, sim_server --extra-json): the sim server is
(re)loaded with it. A chain's "c3_task" fills "c3_prompt" with that task's official command.

* "policy" (optional) must be the running policy server's key (pm/config.py POLICIES); the batch refuses otherwise.
* Within a scene, runs go repeat by repeat, so a stopped batch stays balanced.
* Each run is labelled "<name> · <key> · r<k>": search that on the Results page.
* Progress goes to the terminal and to logs/batch_<name>.log. Ctrl-C stops the current run, then exits.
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
from pm import prompts  # noqa: E402


def status(quiet_s=60):
    """Sim server status, or None if it does not answer for @quiet_s seconds."""
    t0 = time.time()
    while True:
        try:
            return requests.get(f"{C.SIM_URL}/status", timeout=5).json()
        except (requests.RequestException, ValueError):
            if time.time() - t0 > quiet_s:
                return None
            time.sleep(5)


def done_labels():
    """Labels of runs that already finished (for resuming)."""
    out = set()
    for p in (C.CONSOLE_OUT / "runs").glob("*/run.json"):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        res = rec.get("result") or {}
        broken = res.get("failure_reason") in ("policy_connection_lost", "policy_error") or not res.get("steps")
        if rec.get("state") == "done" and rec.get("label") and not broken:
            out.add(rec["label"])
    return out


def stages_of(plan):
    if "stages" in plan:
        return plan["stages"]
    return [{"scene": plan.get("scene"), "runs": plan["runs"]}]


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("plan")
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--no-video", action="store_true")
    args = ap.parse_args()

    from pm import services

    plan = json.loads(Path(args.plan).read_text())
    name, repeats = plan["name"], int(plan.get("repeats", 1))
    finished = done_labels()
    work = []  # (scene, label, run)
    for stage in stages_of(plan):
        for k in range(1, repeats + 1):
            for r in stage["runs"]:
                label = f"{name} · {r['key']} · r{k}"
                if label not in finished:
                    work.append((stage.get("scene"), label, r, stage.get("sim_extra")))
    total = repeats * sum(len(s["runs"]) for s in stages_of(plan))
    print(f"{name}: {total} runs in the plan, {total - len(work)} already done, {len(work)} to run")
    if args.dry_run:
        for scene, label, r, _ in work:
            print(f"  [{scene}] {label}: {r.get('prompt') or '(official command)'} {r.get('start') or ''}")
        return

    pol = services.policy_status()
    if not pol["ready"]:
        raise SystemExit("no policy server is ready on port 8000")
    if plan.get("policy") and pol.get("key") != plan["policy"]:
        raise SystemExit(f"the plan needs policy {plan['policy']!r}, the running server is {pol.get('key')!r}")
    label_policy = C.POLICIES.get(pol.get("key") or "", {}).get("label", "official serve_b1k")
    server = f"prompt-aware: {label_policy}" if pol["prompt_aware"] else "official serve_b1k.py (ignores the typed command)"

    (APP / "logs").mkdir(exist_ok=True)
    with open(APP / "logs" / f"batch_{name}.log", "a") as fh:

        def log(msg):
            line = time.strftime("%Y-%m-%d %H:%M:%S ") + msg
            print(line, flush=True)
            fh.write(line + "\n")
            fh.flush()

        def ensure_scene(scene, extra=None):
            s = status()
            same = s is not None and (s.get("info", {}).get("extra") or None) == (extra or None)
            if s is not None and same and (not scene or s.get("info", {}).get("task") == scene):
                return True
            log(f"loading scene {scene}{' + ' + json.dumps(extra) if extra else ''} (3-5 min)")
            services.request_scene(scene, 0, label_policy, False, extra)
            t0 = time.time()
            while services.procs()["sim"] and time.time() - t0 < 300:
                time.sleep(3)
            rc, out = services.start_pending()
            if rc != 0:
                time.sleep(5)  # an open Live page may have started it already
                if not services.procs()["sim"]:
                    log(f"could not start the sim server: {out}")
                    return False
                log("the sim server was started elsewhere (an open Live page); waiting for it")
            t0 = time.time()
            while time.time() - t0 < 1200:
                time.sleep(10)
                s = status(quiet_s=30)
                info = (s or {}).get("info", {})
                if s and s["state"] == "idle" and info.get("task") == scene and (info.get("extra") or None) == (extra or None):
                    log(f"scene {scene} ready ({(time.time() - t0) / 60:.1f} min)")
                    return True
            log(f"scene {scene} did not become ready")
            return False

        log(f"start {name}: {len(work)} runs, policy {server}")
        for i, (scene, label, r, extra) in enumerate(work, 1):
            if not ensure_scene(scene, extra):
                return
            while (s := status()) is None or s["state"] != "idle":
                if s is None:
                    log("the sim server does not answer; batch ends")
                    return
                time.sleep(5)
            prev = (s.get("last_run") or {}).get("run_id")
            loaded = s.get("info", {}).get("task")
            prompt = r.get("prompt") or prompts.official_command(loaded)
            if not prompt:
                log(f"{label}: no prompt and {loaded} has no official command; skipped")
                continue
            payload = {"prompt": prompt, "label": label, "video": not args.no_video, "policy_server": server}
            for key in ("instance_index", "instance_id", "start"):
                if r.get(key) is not None:
                    payload[key] = json.loads(json.dumps(r[key]))
            chain = (payload.get("start") or {}).get("chain")
            if chain is not None and not chain.get("c3_prompt"):  # point 3: C#3 = another task's official command
                chain["c3_prompt"] = prompts.official_command(chain.get("c3_task"))
            resp = requests.post(f"{C.SIM_URL}/run", json=payload, timeout=10)
            if not resp.ok:
                log(f"could not start {label}: {resp.text}")
                return
            inst = f"train instance {r['instance_id']}" if r.get("instance_id") is not None else \
                f"instance index {r.get('instance_index', '-')}"
            log(f"[{i}/{len(work)}] started {label} ({loaded}, {inst}, "
                f"start {r.get('start', {}).get('mode', 'default')}, memory {r.get('start', {}).get('memory', 'M0')})")  # fmt: skip
            t0 = time.time()
            try:
                while True:
                    time.sleep(10)
                    s = status(quiet_s=120)
                    if s is None:
                        log("the sim server stopped answering; batch ends")
                        return
                    last = s.get("last_run") or {}
                    if s["state"] == "idle" and last.get("run_id") != prev:
                        break
            except KeyboardInterrupt:
                requests.post(f"{C.SIM_URL}/stop", timeout=5)
                log("interrupted: asked the sim server to stop the current run")
                return
            log(
                f"[{i}/{len(work)}] {label}: {last.get('state')} success={last.get('success')} "
                f"q={last.get('q_score')} steps={last.get('steps')} handover={last.get('handover_step')} "
                f"path_m={last.get('path_m')} end_room={last.get('end_room')} "
                f"({(time.time() - t0) / 60:.1f} min) {last.get('run_id')}"
            )
        log(f"end {name}")


if __name__ == "__main__":
    main()
