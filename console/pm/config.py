"""Paths, ports and commands of the PM console. Each value can be overridden by an environment variable."""

import json
import os
from pathlib import Path

APP_DIR = Path(__file__).resolve().parents[1]
STATE_FILE = APP_DIR / "state.json"

# Container and its host folders (same layout as the runbook's Step 1 / R2)
CONTAINER = os.getenv("PM_CONTAINER", "persistent_memory")
IMAGE = os.getenv("PM_IMAGE", "persistent_memory:base")
PM_ROOT = Path(os.getenv("PM_ROOT", "/home/jk/docker/persistent_memory"))
WORKSPACE = PM_ROOT / "workspace"  # = /workspace inside the container
OUTPUTS = WORKSPACE / "outputs"
CONSOLE_OUT = OUTPUTS / "console"  # runs/, bench/, logs/

# Paths inside the container
C_CONSOLE_CODE = "/workspace/code/poc/console"
C_LOGS = "/workspace/outputs/console/logs"
C_RUNS = "/workspace/outputs/console/runs"
C_BENCH = "/workspace/outputs/console/bench"
CONDA_BEHAVIOR = "source /root/miniconda3/etc/profile.d/conda.sh && conda activate behavior6"

# Services (the container uses the host network, so these are host ports too)
SIM_URL = os.getenv("PM_SIM_URL", "http://127.0.0.1:8600")
POLICY_PORT = int(os.getenv("PM_POLICY_PORT", "8000"))
TTYD_PORT = int(os.getenv("PM_TTYD_PORT", "7681"))
TTYD_URL = os.getenv("PM_TTYD_URL", f"http://localhost:{TTYD_PORT}")  # as your browser reaches it (SSH tunnel)

# Benchmark metadata
TASK_JSONL = WORKSPACE / "data/behavior/2026-challenge-task-instances/metadata/task.jsonl"
COMET_TASK_MAPPING = WORKSPACE / "code/openpi-comet/scripts/task_mapping.json"
TASK_MISC_CSV = WORKSPACE / "data/behavior/2026-challenge-task-instances/metadata/B100_task_misc.csv"  # rooms per task
BDDL_DIR = WORKSPACE / "code/BEHAVIOR-1K/bddl3/bddl/activity_definitions"  # <task>/problem0.bddl: the success goal

DOCKER_RUN = [
    "docker", "run", "-d", "--name", CONTAINER, "--gpus", "all", "-e", "NVIDIA_DRIVER_CAPABILITIES=all",
    "--network", "host", "--shm-size=32g", "--ulimit", "memlock=-1", "--ulimit", "stack=67108864",
    "-v", f"{PM_ROOT}/root_home:/root", "-v", f"{PM_ROOT}/workspace:/workspace",
    "--restart", "unless-stopped", IMAGE,
]  # fmt: skip

def _comet_tasks():
    """The 50 BEHAVIOR-2025 tasks Comet's pt50 checkpoint was trained on (its task_mapping.json)."""
    try:
        return sorted(json.loads((WORKSPACE / "code/openpi-comet/scripts/task_mapping.json").read_text()))
    except (OSError, ValueError):
        return []


# Policy servers the console can start. "cmd" runs inside the container (bash -lc).
POLICIES = {
    "pi05_radio": {
        "label": "π0.5 · turning_on_radio checkpoint (openpi, prompt-aware server)",
        "tasks": ["turning_on_radio"],
        "prompt_aware": True,
        "cmd": (
            "cd /workspace/code/openpi && source /root/.local/bin/env && source /workspace/poc.env && "
            "XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 exec uv run python /workspace/code/poc/console/serve_b1k_prompt.py "
            "--robot poc/R1Pro --task b1k/turning_on_radio --repo-id $REPO_ID_RADIO "
            "--policy.config pi05_b1k --policy.dir $CKPT_RADIO "
            f"--control_mode receding_horizon --action_horizon 16 --port {POLICY_PORT}"
        ),
    },
    "comet_pt50": {
        "label": "π0.5 · Comet pt50 checkpoint (50 BEHAVIOR-2025 tasks, prompt-aware server)",
        "tasks": _comet_tasks(),
        "prompt_aware": True,
        "cmd": (
            "cd /workspace/code/openpi-comet && XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 exec .venv/bin/python "
            "/workspace/code/poc/console/serve_comet_prompt.py --task-name turning_on_radio "
            "--policy-config pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k "
            f"--policy-dir /workspace/checkpoints/openpi_comet/pi05-b1kpt50-cs32 --port {POLICY_PORT}"
        ),
    },
}

# Process patterns inside the container
PAT_SIM = "sim_server.py"
PAT_POLICY = "serve_b1k|serve_comet"  # official serve_b1k.py, serve_b1k_prompt.py, serve_comet_prompt.py (regex)
PROMPT_AWARE_SCRIPTS = ("serve_b1k_prompt", "serve_comet_prompt")
PAT_EVAL = "omnigibson.eval.eval"
