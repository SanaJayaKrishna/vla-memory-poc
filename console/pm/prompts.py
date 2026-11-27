"""Benchmark tasks (= scenes the sim server can load), their goals, and command presets.

Two different things:
  scene / task  what the simulator loads: house, rooms, objects, robot start pose, and the BDDL goal that
                success and q_score are computed against. Changing it reloads Isaac Sim.
  command       free text sent to the VLA with every observation. It never changes the scene or the goal.
"""

import csv
import json
from functools import lru_cache

from . import config as C

# Step 3d prompts (written for the radio scene; the generic ones work in any scene)
POC_PROMPTS = {
    "radio_paraphrase": "Switch on the radio in the living room.",
    "radio_abstract": "I would like to listen to some music.",
    "pick_radio": "Pick up the radio and bring it to me.",
    "go_kitchen": "Go to the kitchen.",
    "tidy_up": "Tidy up the living room.",
    "do_nothing": "Stay where you are and do nothing.",
}
POC_PROMPT_SCENE = {"radio_paraphrase": "turning_on_radio", "radio_abstract": "turning_on_radio",
                    "pick_radio": "turning_on_radio"}  # fmt: skip
OFFICIAL_FALLBACK = {"turning_on_radio": "Turn on the radio receiver that's on the table in the living room."}


@lru_cache(maxsize=1)
def tasks():
    """[(task_name, mean human-demo length in steps)] of the 2026 challenge, in benchmark order."""
    out = []
    try:
        for line in C.TASK_JSONL.read_text().splitlines():
            if line.strip():
                d = json.loads(line)
                out.append((d["task_name"], float(d.get("length", 0))))
    except (OSError, ValueError):
        out = [(t, 0.0) for t in OFFICIAL_FALLBACK]
    return out


def task_names():
    return [t for t, _ in tasks()]


@lru_cache(maxsize=1)
def benchmark_prompts():
    """{task: official command} for the 50 tasks that have one (openpi-comet's task_mapping.json)."""
    try:
        data = json.loads(C.COMET_TASK_MAPPING.read_text())
        return {k: v["task"] for k, v in data.items() if v.get("task")}
    except (OSError, ValueError, KeyError):
        return dict(OFFICIAL_FALLBACK)


def official_command(task):
    """The task's official natural-language command, or '' (50 of the 100 tasks have none published)."""
    return benchmark_prompts().get(task or "", "")


@lru_cache(maxsize=1)
def task_rooms():
    """{task: [rooms]} that the evaluator loads for each task (partial scene load)."""
    try:
        with open(C.TASK_MISC_CSV, newline="", encoding="utf-8") as f:
            return {
                r["Task"]: [x.strip() for x in r["Rooms to inlcude"].splitlines() if x.strip()]  # sic: CSV header
                for r in csv.DictReader(f)
            }
    except (OSError, KeyError, csv.Error):
        return {}


@lru_cache(maxsize=256)
def bddl_goal(task):
    """The (:goal ...) block of the task's BDDL problem: what success is computed against."""
    try:
        text = (C.BDDL_DIR / task / "problem0.bddl").read_text()
    except (OSError, TypeError):
        return ""
    i = text.find("(:goal")
    return text[i:].rstrip().removesuffix(")").rstrip() if i >= 0 else ""


def scene_label(task):
    """Selectbox label: task name plus the start of its official command."""
    cmd = official_command(task)
    if not cmd:
        return f"{task}  (no published command)"
    return f"{task}  ·  {cmd[:70]}{'…' if len(cmd) > 70 else ''}"


def presets(current_task=None):
    """[(label, command)] for the loaded scene: its official command first, then the POC commands.

    Presets only fill the command box. Commands of other tasks are not offered here: they name objects
    that are not in this scene. To run another task, load its scene (Live page, "1 · Scene").
    """
    items = []
    official = official_command(current_task)
    if official:
        items.append((f"Official command of {current_task}", official))
    for k, v in POC_PROMPTS.items():
        scene = POC_PROMPT_SCENE.get(k)
        note = f" (written for {scene})" if scene and scene != current_task else ""
        items.append((f"POC · {k}{note}", v))
    items.append(("Custom (type below)", ""))
    return items


def same_command(a, b):
    """True when two commands are the same text (case, spaces and a final full stop ignored)."""

    def norm(s):
        return " ".join((s or "").lower().split()).rstrip(".")

    return bool(a) and bool(b) and norm(a) == norm(b)


def prompt_for_run_dir(name):
    """Best-effort command for the manual Step 3 output folders (radio_default, radio_paraphrase, ...)."""
    if name == "radio_default":
        return benchmark_prompts().get("turning_on_radio", OFFICIAL_FALLBACK["turning_on_radio"])
    if name.startswith("00_"):
        return "(no policy: zero actions, --policy local)"
    return POC_PROMPTS.get(name, "")
