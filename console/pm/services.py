"""Container, GPU and the three in-container services: policy server, sim server, official evaluator."""

import json
import re
import shlex
import time

import requests

from . import config as C
from . import sim
from .shell import dexec, run


# ---------------------------------------------------------------- container
def container():
    rc, out = run(["docker", "inspect", "-f", "{{.State.Status}}|{{.State.StartedAt}}", C.CONTAINER], log=False)
    if rc != 0:
        return {"status": "missing", "started": ""}
    status, started = (out.split("|", 1) + [""])[:2]
    return {"status": status.strip(), "started": started.strip()[:19].replace("T", " ")}


def container_start():
    return run(["docker", "start", C.CONTAINER], timeout=60)


def container_stop():
    return run(["docker", "stop", C.CONTAINER], timeout=180)


def container_create():
    return run(C.DOCKER_RUN, timeout=180)


# ---------------------------------------------------------------- GPU
def gpu():
    rc, out = run(
        ["nvidia-smi", "--query-gpu=name,driver_version,memory.used,memory.total,utilization.gpu",
         "--format=csv,noheader,nounits"],
        log=False, timeout=10,
    )  # fmt: skip
    if rc != 0 or not out:
        return None
    name, driver, used, total, util = [x.strip() for x in out.splitlines()[0].split(",")]
    return {"name": name, "driver": driver, "used_gb": int(used) / 1024, "total_gb": int(total) / 1024, "util": int(util)}


# ---------------------------------------------------------------- processes in the container
def procs():
    """{"sim": [...], "policy": [...], "eval": [...]} of (pid, cmdline) inside the container."""
    out = {"sim": [], "policy": [], "eval": []}
    if container()["status"] != "running":
        return out
    pattern = f"{C.PAT_SIM}|{C.PAT_POLICY}|{C.PAT_EVAL}"
    rc, text = dexec(f"pgrep -af '{pattern}' | grep -v pgrep || true", log=False, timeout=15)
    for line in text.splitlines():
        pid, _, cmd = line.partition(" ")
        if not pid.isdigit() or cmd.startswith("bash "):
            continue
        kind = "sim" if C.PAT_SIM in cmd else "policy" if re.search(C.PAT_POLICY, cmd) else "eval"
        out[kind].append((int(pid), cmd))
    return out


def policy_status(p=None):
    p = p if p is not None else procs()
    cmds = [cmd for _, cmd in p["policy"]]
    try:
        healthy = requests.get(f"http://127.0.0.1:{C.POLICY_PORT}/healthz", timeout=1).ok
    except requests.RequestException:
        healthy = False
    state = load_state()
    return {
        "running": bool(cmds),
        "ready": healthy,
        "prompt_aware": any(s in c for c in cmds for s in C.PROMPT_AWARE_SCRIPTS),
        "key": state.get("policy_key") if any(s in c for c in cmds for s in C.PROMPT_AWARE_SCRIPTS) else None,
        "cmd": cmds[-1] if cmds else "",
    }


# ---------------------------------------------------------------- console state (host side)
def load_state():
    try:
        return json.loads(C.STATE_FILE.read_text())
    except (OSError, ValueError):
        return {}


def save_state(**kw):
    state = load_state()
    state.update(kw)
    C.STATE_FILE.write_text(json.dumps(state, indent=2))


# ---------------------------------------------------------------- deploy console scripts into the container
def deploy():
    rc, out = dexec(f"mkdir -p {C.C_CONSOLE_CODE} {C.C_LOGS} {C.C_RUNS} {C.C_BENCH}")
    if rc != 0:
        return rc, out
    return run(["docker", "cp", f"{C.APP_DIR}/container/.", f"{C.CONTAINER}:{C.C_CONSOLE_CODE}/"])


# ---------------------------------------------------------------- policy server
def start_policy(key):
    p = procs()
    if p["policy"]:
        return 1, "A policy server is already running. Stop it first."
    rc, out = deploy()
    if rc != 0:
        return rc, out
    cmd = C.POLICIES[key]["cmd"] + f" > {C.C_LOGS}/policy_server.log 2>&1"
    rc, out = dexec(cmd, detach=True)
    if rc == 0:
        save_state(policy_key=key, policy_started=time.time())
    return rc, out or "started (loading the checkpoint takes 1-2 min)"


def stop_policy():
    return dexec(f"pkill -INT -f '{C.PAT_POLICY}' || true")


def switch_policy(key, wait_s=45):
    """Stop whatever policy server runs on the port (e.g. the official serve_b1k.py) and start @key."""
    if procs()["policy"]:
        stop_policy()
        for _ in range(wait_s):
            time.sleep(1)
            if not procs()["policy"]:
                break
        else:
            return 1, f"the running policy server did not stop within {wait_s} s"
    return start_policy(key)


# ---------------------------------------------------------------- sim server
def start_sim(task, instance_index, policy_label="", full_scene=False, extra=None):
    p = procs()
    if p["sim"]:
        return 1, "The sim server is already running."
    if p["eval"]:
        return 1, "An official evaluation is running on the GPU. Wait for it or stop it (Benchmark page)."
    rc, out = deploy()
    if rc != 0:
        return rc, out
    args = [
        "python", "-u", "sim_server.py", "--task-name", task, "--instance-index", str(int(instance_index)),
        "--policy-port", str(C.POLICY_PORT), "--policy-label", policy_label,
    ] + (["--full-scene"] if full_scene else []) + (["--extra-json", json.dumps(extra)] if extra else [])  # fmt: skip
    cmd = f"{C.CONDA_BEHAVIOR} && cd {C.C_CONSOLE_CODE} && exec {shlex.join(args)} > {C.C_LOGS}/sim_server.log 2>&1"
    rc, out = dexec(cmd, detach=True)
    if rc == 0:
        save_state(sim_task=task, sim_instance_index=int(instance_index), sim_full_scene=bool(full_scene),
                   sim_extra=extra or None)  # fmt: skip
    return rc, out or "started (loading the scene takes ~3-5 min)"


def stop_sim():
    ok, _ = sim.post("/shutdown")
    if ok:
        return 0, "shutdown requested"
    return dexec(f"pkill -INT -f {C.PAT_SIM} || true")


def kill_sim():
    """Last resort when the sim server does not exit after /shutdown."""
    return dexec(f"pkill -KILL -f {C.PAT_SIM} || true")


# A scene change = stop the running sim server, then start it with the new task once the old process is gone.
# The request is kept in state.json ("pending_sim"), so it survives page changes; the Live page finishes it.
def request_scene(task, instance_index, policy_label="", full_scene=False, extra=None):
    """@extra: point-3 chains, objects added from another task (sim_server --extra-json)."""
    save_state(pending_sim={"task": task, "index": int(instance_index), "label": policy_label,
                            "full_scene": bool(full_scene), "extra": extra or None, "time": time.time()})  # fmt: skip
    if procs()["sim"]:
        return stop_sim()
    return start_pending()


def pending_sim():
    return load_state().get("pending_sim") or None


def cancel_pending():
    save_state(pending_sim=None)


def start_pending():
    pend = pending_sim()
    if not pend:
        return 1, "no scene change is pending"
    if procs()["sim"]:
        return 1, "the previous sim server is still closing"
    save_state(pending_sim=None)
    return start_sim(pend["task"], pend["index"], pend.get("label", ""), pend.get("full_scene", False), pend.get("extra"))


# ---------------------------------------------------------------- official evaluator (benchmark)
def start_bench(task, instance_indices, num_rollouts=1, policy_label="", write_video=True):
    p = procs()
    if p["eval"]:
        return 1, "An official evaluation is already running."
    if p["sim"]:
        return 1, "The sim server holds the GPU. Stop it first (Live or System page)."
    indices = [int(i) for i in instance_indices]
    stamp = time.strftime("%Y%m%d_%H%M%S")
    out_dir = f"{C.C_BENCH}/{stamp}_{task}"
    meta = {
        "bench_id": f"{stamp}_{task}", "task": task, "instance_indices": indices, "num_rollouts": num_rollouts,
        "policy_label": policy_label, "started": time.strftime("%Y-%m-%d %H:%M:%S"),
        "prompt": "server default (official task prompt)",
    }  # fmt: skip
    args = [
        "python", "-m", "omnigibson.eval.eval", "--task-name", task, "--host", "127.0.0.1",
        "--port", str(C.POLICY_PORT), "--instance-indices", *map(str, indices), "--num-envs", str(len(indices)),
        "--num-rollouts", str(int(num_rollouts)), "--output-dir", out_dir,
    ] + (["--write-video"] if write_video else [])  # fmt: skip
    cmd = (
        f"{C.CONDA_BEHAVIOR} && mkdir -p {out_dir} && echo {shlex.quote(json.dumps(meta))} > {out_dir}/bench.json && "
        f"cd /workspace/code/BEHAVIOR-1K && exec {shlex.join(args)} > {out_dir}/eval.log 2>&1"
    )
    rc, out = dexec(cmd, detach=True)
    if rc == 0:
        save_state(bench_dir=out_dir)
    return rc, out or f"started: {out_dir}"


def stop_bench():
    return dexec(f"pkill -INT -f {C.PAT_EVAL} || true")
