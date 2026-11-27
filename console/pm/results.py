"""Collect every evaluation result under /workspace/outputs into one table.

Sources:
  console  outputs/console/runs/<run>/run.json (+ json/, videos/)   runs started from the Live page
  bench    outputs/console/bench/<run>/bench.json + json/*.json      official evaluator from the Benchmark page
  manual   outputs/step3/<name>/json/*.json                          runs typed by hand (runbook Step 3)
"""

import json
import os
import re
import time
from pathlib import Path

from . import config as C
from .prompts import benchmark_prompts, official_command, prompt_for_run_dir, same_command


def _server_default(task):
    """What the policy server uses when it ignores the request's command: the task's official command."""
    official = benchmark_prompts().get(task or "")
    return f"(server default) {official}" if official else "(server default)"


def _command_ignored(rec):
    """True when a console run went to the official serve_b1k.py, which ignores the typed command."""
    return (
        str(rec.get("policy_server", "")).startswith("official")
        or "command ignored" in str(rec.get("label", ""))
        or "official serve_b1k" in str(rec.get("policy_label", ""))
    )


def _load(path):
    try:
        return json.loads(Path(path).read_text())
    except (OSError, ValueError):
        return None


def _trained_tasks(policy_label):
    """Tasks the checkpoint behind @policy_label was fine-tuned on, or None if unknown."""
    for p in C.POLICIES.values():
        if p["label"] == policy_label:
            return p["tasks"]
    if "radio" in (policy_label or ""):
        return ["turning_on_radio"]
    return None


def _matches_goal(command_used, scene):
    """yes / no / '' : was the policy given the scene's own command (the goal success is checked against)?"""
    if not command_used or command_used.startswith("(no policy"):
        return ""
    if command_used.startswith("(server default)"):
        return "yes"
    goal = official_command(scene)
    if not goal:
        return ""
    return "yes" if same_command(command_used, goal) else "no"


def short_obj(name):
    """BDDL instance name -> short label: radio_receiver.n.01_1 -> radio_receiver_1."""
    return f"{name.split('.')[0]}_{name.rsplit('_', 1)[-1]}" if "." in name else name


def _trace_cols(trace):
    """Columns from the sim server's trace summary (Live runs since 14 Nov; empty for older runs)."""
    trace = trace or {}
    objects = trace.get("objects", {})
    return {
        "path_m": trace.get("path_m"),
        "end_room": (trace.get("end") or {}).get("room") or "",
        "reached": ", ".join(short_obj(n) for n, o in objects.items() if o.get("reach_step") is not None),
        "grasped": ", ".join(short_obj(n) for n in trace.get("grasped", [])),
    }


def _row(source, run, run_dir, res, **extra):
    res = res or {}
    t = res.get("time", {}) or {}
    scene = res.get("task", extra.get("task", ""))
    command_used = extra.get("command_used", extra.get("prompt", ""))
    policy = extra.get("policy", "")
    trained = _trained_tasks(policy)
    return {
        "source": source,
        "run": run,
        "scene": scene,  # the BEHAVIOR task loaded in the simulator; success is checked against its goal
        "instance": res.get("instance_id", extra.get("instance_id")),
        "start": (extra.get("start") or {}).get("mode", "default"),
        "memory": (extra.get("start") or {}).get("memory", "M0"),
        "rollout": res.get("rollout_id", 0),
        "prompt": extra.get("prompt", ""),  # what was typed / requested
        "command_used": command_used,  # what the policy actually received
        "matches_goal": _matches_goal(command_used, scene),
        "goal": official_command(scene) or "(BDDL goal only)",
        "policy": policy,
        "trained_on_scene": "" if trained is None or not policy else ("yes" if scene in trained else "no"),
        "label": extra.get("label", ""),
        "success": res.get("success"),
        "q_score": (res.get("q_score") or {}).get("final"),
        "steps": res.get("steps"),
        "sim_time_s": t.get("simulator_time"),
        "failure": res.get("failure_reason", ""),
        **_trace_cols(extra.get("trace")),
        "state": extra.get("state", "done"),
        "when": extra.get("when", ""),
        "dir": str(run_dir),
    }


def _mtime(p):
    try:
        return os.path.getmtime(p)
    except OSError:
        return 0


def _manual_policy(name):
    """Runbook Step 3 runs: the radio checkpoint on the official serve_b1k.py, except the zero-action smoke tests."""
    return "" if name.startswith("00_") else "pi05 radio (official serve_b1k, 3b)"


def scan():
    rows = []
    # console runs
    for run_json in sorted((C.CONSOLE_OUT / "runs").glob("*/run.json")):
        rec = _load(run_json) or {}
        prompt = rec.get("prompt", "")
        used = _server_default(rec.get("task")) if _command_ignored(rec) else prompt
        rows.append(
            _row("console", rec.get("run_id", run_json.parent.name), run_json.parent, rec.get("result"),
                 task=rec.get("task"), instance_id=rec.get("instance_id"), prompt=prompt, command_used=used,
                 policy=str(rec.get("policy_server") or rec.get("policy_label", "")).removeprefix("prompt-aware: "),
                 label=rec.get("label", ""), state=rec.get("state", ""),
                 when=rec.get("started", ""), trace=rec.get("trace_summary"),
                 start=rec.get("start") or rec.get("start_request"))
        )  # fmt: skip
    # official evaluator from the console (the evaluator sends no command -> server default)
    for bench_dir in sorted((C.CONSOLE_OUT / "bench").glob("*")):
        meta = _load(bench_dir / "bench.json") or {}
        results = sorted((bench_dir / "json").glob("*.json"))
        for res_path in results:
            res = _load(res_path) or {}
            rows.append(
                _row("bench", bench_dir.name, bench_dir, res, prompt=meta.get("prompt", ""),
                     command_used=_server_default(res.get("task", meta.get("task"))),
                     policy=meta.get("policy_label", ""), label=meta.get("policy_label", ""),
                     when=meta.get("started", ""))
            )  # fmt: skip
        if not results:
            rows.append(_row("bench", bench_dir.name, bench_dir, None, task=meta.get("task", ""),
                             policy=meta.get("policy_label", ""), label=meta.get("policy_label", ""),
                             state="running or failed",
                             when=meta.get("started", "")))  # fmt: skip
    # manual runs (runbook Step 3)
    for res_path in sorted((C.OUTPUTS).glob("step*/*/json/*.json")):
        run_dir = res_path.parent.parent
        rows.append(
            _row("manual", f"{run_dir.parent.name}/{run_dir.name}", run_dir, _load(res_path),
                 prompt=prompt_for_run_dir(run_dir.name), policy=_manual_policy(run_dir.name),
                 when=time.strftime("%Y-%m-%d %H:%M:%S", time.localtime(_mtime(res_path))))
        )  # fmt: skip
    rows.sort(key=lambda r: r["when"] or "", reverse=True)
    return rows


def videos(run_dir):
    """The run's mp4 files, third-person camera first."""
    vdir = Path(run_dir) / "videos"
    if not vdir.is_dir():
        return []
    return sorted(vdir.glob("*.mp4"), key=lambda p: (p.name != "follow.mp4", p.name))


def video_label(path):
    """Tab title for a run video.

    follow.mp4                      the console's third-person camera
    <task>_<instance>_<rollout>.mp4 the evaluator's robot-camera video (wrist cameras on the left, head on the right)
    """
    name = Path(path).name
    if name == "follow.mp4":
        return "Third-person camera"
    m = re.search(r"_(\d+)_(\d+)\.mp4$", name)
    return f"Robot cameras · instance {m.group(1)}" + (f" · rollout {m.group(2)}" if m.group(2) != "0" else "") if m else name


def console_run_dir(run_id):
    """Host folder of a Live run."""
    return C.CONSOLE_OUT / "runs" / run_id


def latest_console_run():
    """Newest finished Live run on disk, shaped like the sim server's last_run (used after a sim restart)."""
    for run_json in sorted((C.CONSOLE_OUT / "runs").glob("*/run.json"), reverse=True):
        rec = _load(run_json) or {}
        if rec.get("state") in (None, "running"):
            continue
        res = rec.get("result") or {}
        return {
            "run_id": rec.get("run_id", run_json.parent.name),
            "task": rec.get("task"),
            "state": rec["state"],
            "success": res.get("success"),
            "q_score": (res.get("q_score") or {}).get("final"),
            "steps": res.get("steps"),
            "failure_reason": res.get("failure_reason"),
        }
    return None
