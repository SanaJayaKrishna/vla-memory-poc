# VLA Memory POC Handbook

*13 Nov 2026 · covers the setup on **gpu-host** as of this date.*

How the VLA + memory proof of concept is set up, how to use the PM Console app, what it can and cannot do, and how it works inside. Step-by-step history and every command that was run are in `Documents\VLA-Memory-POC-Runbook.md`. The architecture diagram is at https://sanajayakrishna.github.io/vla-memory-poc/console.html#architecture.

**Contents**
1. [Overview](#1-overview)
2. [Architecture](#2-architecture)
3. [Machines, versions and folders](#3-machines-versions-and-folders)
4. [Setup and recovery](#4-setup-and-recovery)
5. [Using the PM Console](#5-using-the-pm-console)
6. [Workflows](#6-workflows)
7. [How it works inside](#7-how-it-works-inside)
8. [Limitations and known issues](#8-limitations-and-known-issues)
9. [Troubleshooting](#9-troubleshooting)
10. [Decisions and history](#10-decisions-and-history)
11. [Reference](#11-reference)

---

## 1. Overview

### Goal

Compare memory setups for long-horizon robot tasks in a simulated house. The setup is held fixed: **one robot** (Galaxea R1Pro, a wheeled two-arm robot), **one vision-language-action model** (π0.5) and **one benchmark** (BEHAVIOR-1K). **Memory is the only variable.**

The POC is inference only: existing models and checkpoints are downloaded and run, and nothing is trained or fine-tuned. The plan is in `Documents\VLA-Memory-POC-Plan.md`.

### The eight planned steps

| # | Step | Status (17 Nov) |
|---|---|---|
| 1 | Container `persistent_memory` with persistent volumes | ✅ done |
| 2 | Robot, simulator, benchmark and π0.5 installed | ✅ done (on Isaac Sim 6.0.1, see §10) |
| 3 | Abstract commands that are not benchmark tasks | ✅ done: the radio checkpoint ignores the command (7 commands × 2, identical); Comet follows "Go to the kitchen" but not "do nothing" (step3e, 17 Nov; control step3f) |
| 4 | Five benchmark tasks, objects in view | ✅ done with Comet: 2/9 clean episodes succeeded, object reached 8/9 (one radio run excluded, see 17 Nov below) |
| 5 | Out-of-view tasks | ✅ done: V0/V1/V2 × 5 instances; V1 ≈ V2 (no memory in the VLA) |
| 6 | House tour that builds memory in each memory block | ✅ done: with memory 10/10 reached the radio in another room, without 2/6 |
| 7 | Same out-of-view tasks, one memory block at a time | ✅ done: search 13.3 → 5.2 s (radio checkpoint), 16.8 → 7.2 s (Comet, property A) |
| 8 | Conclusions | ✅ in the Knowledge Wiki (Conclusions section, properties A–E); probe B (moved target) done 14 Nov, 22:45 |

### What exists today

- **The container** `persistent_memory` on gpu-host, with all data (37 GB) and both checkpoints (29 GB) on host volumes.
- **The simulator stack:** Isaac Sim 6.0.1 + OmniGibson from BEHAVIOR-1K `main`, in the conda env `behavior6`.
- **Two policy-server environments** (openpi and openpi-comet), and a **prompt-aware π0.5 policy server** written for this POC.
- **PM Console**, a Streamlit app that is the single entry point. It has:
  - a live robot view and a command box;
  - official benchmark runs;
  - a results table with videos;
  - browser terminals;
  - start/stop for the container and the servers.

### Results

The **Final Report** (https://sanajayakrishna.github.io/vla-memory-poc/results.html#phase1, 17 Nov) states the results with claim sheets as evidence; the working notes are in the **Knowledge Wiki** (https://sanajayakrishna.github.io/vla-memory-poc/). In short (simulation, radio task unless stated):

| Finding | Numbers |
|---|---|
| The VLAs keep no memory | V2 (seen, then turned away) 13.3 s to find the radio again; V1 (never seen) 12.8 s |
| External memory more than halves the search | radio checkpoint 13.3 s → 5.2 s (oracle) / 5.3 s (object map); Comet 16.8 s → 7.2 s, same memory code |
| Across rooms memory decides reachability | after the tour: with memory 10/10 reached the radio in ~11 s; without 2/6 (fastest 40 s) |
| A memory that is not updated misleads (probe B) | radio moved while out of view: stale object map 41 s to reach (0/5 within 20 s), no memory 12.8 s, oracle 3.9 s |
| Manipulation limits success | Comet 2/9 clean Step 4 episodes (object reached 8/9); all valid runs: radio checkpoint 1/84 (with memory), Comet 4/39 (radio scene 2/31) |
| Language is used only in part | radio checkpoint: 7 commands, identical behaviour; Comet: "Go to the kitchen" 2/2 in the kitchen, the other 6 commands all led to the radio |

Evidence (videos + keyframe sheets per claim, 13 claims, 32 runs): `/workspace/outputs/evidence/` on gpu-host, copied to `Documents\VLA-Memory-POC-Evidence\` (final copy 17 Nov, 436 MB; open `index.md` first).

**Baseline Report** (https://sanajayakrishna.github.io/vla-memory-poc/results.html#point1, from 18 Nov) restructures the POC into four points: in-view tasks, out-of-view tasks without memory, memory types on those tasks, comparison. Point 1 done 18 Nov: Comet, five tasks (radio, hanging pictures, spraying for bugs, camera on tripod, clean a trumpet) with the objects in view, 0/10 completed (goal score 0), first object reached 10/10, picked up 4/10. Its evidence: spec `container/evidence_baseline.json` → `/workspace/outputs/evidence_baseline/` (5 claims, plus `videos/p1_*.mp4`: third-person over robot cameras, ≤13 MB each, made with the container's ffmpeg), copied to `Documents\VLA-Memory-POC-Baseline-Evidence\` (387 MB). The container's `code/poc/console/` is root-owned: put new files there with `docker cp`.

**Early baseline runs (11–12 Nov), before the console experiments:**

| Run | Command | Result |
|---|---|---|
| 3c baseline (by hand) | `turning_on_radio`, official command | ❌ timeout at 3,225 steps. Drove to the radio and grasped it, never switched it on |
| Console run, 11 Nov | same (the official server ignored the typed command) | ❌ same behaviour |
| Console run, 12 Nov | `picking_up_trash`, official command, **radio** checkpoint | ❌ timeout at 7,902 steps. Expected: this checkpoint never learned the task |

**Reading (12 Nov):** π0.5 still perceives and navigates on Isaac Sim 6.0.1 (it finds and grasps the right object), but had not completed a task yet. Later runs measured it: the radio checkpoint completed the radio task once in 81 runs, with memory; Comet 4 times in 26 (see Results above).

---

## 2. Architecture

```
YOUR PC (Windows)
  Browser  ──►  SSH tunnel  (-L 8510:localhost:8510  -L 7681:localhost:7681)
                    │  one ssh connection
                    ▼
GPU-HOST (Ubuntu 26.04, NVIDIA 595.99.02, RTX PRO 6000 96 GB)
  PM Console (Streamlit, 127.0.0.1:8510) ──docker CLI──► Docker engine ──exec -d──┐
  ttyd (127.0.0.1:7681) ──► tmux sessions ──docker exec -it──────────────────────┤
                                                                                  ▼
  CONTAINER persistent_memory (--network host, --gpus all)
    conda env behavior6 (Isaac Sim 6.0.1 + OmniGibson)      openpi env (uv, JAX)
      sim_server.py  127.0.0.1:8600  ◄──── WebSocket :8000 ────►  serve_b1k_prompt.py
        (BEHAVIOR evaluator + LivePolicy)   obs + prompt / action    (π0.5 checkpoint)
      omnigibson.eval.eval (official) ─────► same :8000, no prompt
  Host folders: /home/jk/docker/persistent_memory/{root_home→/root, workspace→/workspace}
```

**The parts:**
- **Your PC** only runs a browser and an SSH tunnel. Both ports travel over one SSH connection, so nothing on gpu-host needs to be open to the network except SSH.
- **The gpu-host host** runs the PM Console and ttyd (web terminals). Both listen on 127.0.0.1 only. The PM Console controls the container through the Docker CLI as user `jk`.
- **The container** runs the heavy programs:
  - **Sim server:** Isaac Sim with one BEHAVIOR task loaded, controlled over HTTP on port 8600.
  - **Policy server:** π0.5 on JAX, serving actions over a WebSocket on port 8000.
  - **Official evaluator**, run for benchmark numbers.
- **The control loop:** on every simulator step, the sim server sends the robot's camera images, its joint state and the current command to the policy server, which sends back one action. That one WebSocket is where the memory layer will sit in Steps 6–7.

**Ports**

| Port | Who listens | Bound to | Reached from |
|---|---|---|---|
| 22 | sshd (host) | all interfaces | your PC |
| 8510 | PM Console (Streamlit) | 127.0.0.1 | your PC, through the tunnel |
| 7681 | ttyd (terminals) | 127.0.0.1 (`lo`) | your PC, through the tunnel |
| 8600 | sim server | 127.0.0.1 | PM Console |
| 8000 | policy server (π0.5) | **0.0.0.0**, so the LAN can reach it | sim server, evaluator, PM Console (`/healthz`) |

---

## 3. Machines, versions and folders

### Host: gpu-host

| Item | Value |
|---|---|
| Access | `ssh gpu-host` (user `jk`). `jk` is in the `sudo` and `docker` groups |
| OS | Ubuntu 26.04, kernel 7.0.0-43. **unattended-upgrades is on** (see §8) |
| GPU | NVIDIA RTX PRO 6000 Blackwell Server Edition, 96 GB |
| Driver | 595.99.02 (CUDA 13.2 driver API). Also used by your Isaac Sim 6.1 data-collection work |
| Desktop | GNOME, with a Chrome Remote Desktop session for `jk`. Firefox is installed; there is no dedicated video player |
| Docker | with the NVIDIA container toolkit (CDI spec in `/var/run/cdi/nvidia.yaml`) |
| Other images | `nvcr.io/nvidia/isaac-sim:6.1.0` (data collection; its container was removed) |

### Container

| Item | Value |
|---|---|
| Name / image | `persistent_memory` / `persistent_memory:base` (OS layer only; Dockerfile in `$PM_ROOT/build`) |
| Flags | `--gpus all -e NVIDIA_DRIVER_CAPABILITIES=all --network host --shm-size=32g --ulimit memlock=-1 --ulimit stack=67108864 --restart unless-stopped` |
| Volumes | `$PM_ROOT/root_home → /root`, `$PM_ROOT/workspace → /workspace`, with `PM_ROOT=/home/jk/docker/persistent_memory` |
| Environment | `OMNIGIBSON_DATA_PATH=/workspace/data/behavior`, `OMNIGIBSON_HEADLESS=1` (set in the image) |
| User inside | root, so files written by the container on the volumes are owned by root but world-readable |

### Software environments

| Environment | Where | Contents | Used by |
|---|---|---|---|
| `behavior6` (conda) | `/root/miniconda3/envs/behavior6` | Python 3.12.16, isaacsim 6.0.1.0, OmniGibson 3.9.3 (editable, from `/workspace/code/BEHAVIOR-1K/OmniGibson`), torch 2.11.0, warp-lang 1.12.0, lerobot 0.6.2, bddl 3.7.0, websockets 17.4 | sim server, official evaluator |
| openpi (uv) | `/workspace/code/openpi/.venv` | Python 3.11, JAX 0.5.3. Branch `behavior` of wensi-ai/openpi at `0cc8e35` | π0.5 policy server |
| openpi-comet (uv) | `/workspace/code/openpi-comet/.venv` | Team Comet's fork, lerobot 0.3.4 | Comet checkpoint (Step 4, not wired yet) |
| `behavior` (conda) | `/root/miniconda3/envs/behavior` | the old Isaac Sim 5.1 env. **Retired**: its editable paths now point at `main` | nothing; delete with `conda env remove -n behavior` when you want the space |
| console (venv) | `~/pm_console/.venv` on the host | Python 3.14.4, Streamlit 1.67.0, pandas, requests | PM Console |

**Rule for the uv projects:** use only `uv sync` and `uv run`. Never `uv pip install` into them and never `uv lock --upgrade`, because their lock files pin versions that a newer resolve breaks.

### Folders (paths inside the container; on the host, prefix `/home/jk/docker/persistent_memory`)

| Path | Contents |
|---|---|
| `/workspace/data/behavior/` | `behavior-1k-assets` (3.9.0), `omnigibson-robot-assets` (3.8.2), `2026-challenge-task-instances` (100 tasks; `metadata/task.jsonl` has each task's mean human-demo length; `metadata/B100_task_misc.csv` lists the rooms each task loads), `omnigibson.key`. About 37 GB |
| `/workspace/checkpoints/pi05_b1k_radio/pi05_turn_on_the_radio/` | π0.5 for `turning_on_radio`: `params/` (12 GB), `assets/turning_on_radio/norm_stats.json` |
| `/workspace/checkpoints/openpi_comet/pi05-b1kpt50-cs32/` | Comet's π0.5 trained on 50 tasks: `params/` (12 GB) |
| `/workspace/poc.env` | `CKPT_RADIO=…/pi05_turn_on_the_radio`, `REPO_ID_RADIO=turning_on_radio` |
| `/workspace/code/BEHAVIOR-1K/` | BEHAVIOR-1K `main` pinned at `b544acbbb76b461349bcba21f93b870b11da6608` |
| `/workspace/code/BEHAVIOR-1K-v3.9.4/` | the old release, kept for reference |
| `/workspace/code/openpi/` | openpi, plus the POC file `src/openpi/configs/robots/poc.py` (§7.4) |
| `/workspace/code/openpi-comet/` | Comet's openpi fork; `scripts/task_mapping.json` holds the official command for 50 tasks |
| `/workspace/code/poc/` | `isaac_launch_test.py`, `eval_live.py` (the parked WebRTC attempt), `console/` (copies of the console's container scripts) |
| `/workspace/outputs/` | all results and logs (§7.10) |
| `~/pm_console/` (host) | the PM Console source: `app.py`, `pm/`, `views/`, `container/`, `run.sh`, `README.md`, `.venv/`, `bin/ttyd`, `logs/`, `state.json` |

Isaac Sim's own logs (Kit logs) are in `/workspace/code/BEHAVIOR-1K/OmniGibson/appdata/local/logs/Kit/OmniGibson/3.9/kit_*.log`.

---

## 4. Setup and recovery

### 4.1 After a reboot of gpu-host (the usual case)

| What | Comes back by itself? | What to do |
|---|---|---|
| Container `persistent_memory` | yes (`--restart unless-stopped`) | nothing |
| PM Console + ttyd | **no** | `~/pm_console/run.sh start` on the host |
| Policy server, sim server | **no** | start them from the console's System page. Loading takes 1–2 min (policy) and 3–5 min (sim) |
| Your tmux sessions | no | recreated when you open a terminal tab |

### 4.2 Opening the console from your PC

```powershell
ssh -N -L 8510:localhost:8510 -L 7681:localhost:7681 gpu-host
```
Then browse to **http://localhost:8510** (not 8501). Alternatively, in VS Code connected to gpu-host, use the Ports tab and choose Forward a Port for 8510 and 7681. If VS Code picks a different local port, use the one it shows. The Terminals page needs 7681 forwarded as well.

### 4.3 Reinstalling the console (host)

```bash
cd ~/pm_console
python3 -m venv .venv && .venv/bin/pip install --upgrade pip && .venv/bin/pip install -r requirements.txt
curl -L -o bin/ttyd https://github.com/tsl0922/ttyd/releases/download/1.7.7/ttyd.x86_64 && chmod +x bin/ttyd
./run.sh start          # also: stop | restart | status
```

The console's source of truth is `~/pm_console` on the host. The scripts in `container/` are copied into the container (`/workspace/code/poc/console/`) every time the console starts a server, so editing them on the host and restarting that server is enough.

### 4.4 Recreating the container (volumes are kept)

```bash
docker stop persistent_memory; docker rm persistent_memory      # deletes only the container
PM_ROOT=/home/jk/docker/persistent_memory
docker run -d --name persistent_memory --gpus all -e NVIDIA_DRIVER_CAPABILITIES=all \
  --network host --shm-size=32g --ulimit memlock=-1 --ulimit stack=67108864 \
  -v $PM_ROOT/root_home:/root -v $PM_ROOT/workspace:/workspace \
  --restart unless-stopped persistent_memory:base
```
The System page's **Create container** button runs the same `docker run` when the container is missing. Everything installed lives on the volumes, so a recreated container has every env, dataset and checkpoint.

### 4.5 Rebuilding the simulator env `behavior6` (only if it breaks)

```bash
# inside the container
source /root/miniconda3/etc/profile.d/conda.sh; conda activate base
cd /workspace/code/BEHAVIOR-1K          # main @ b544acb
./setup.sh --new-env behavior6 --omnigibson --bddl --joylo --eval --cuda-version 12.8   # answer 'y' to the terms prompt
conda activate behavior6
pip install warp-lang==1.12.0           # main still lists warp only under [primitives]
python -u /workspace/code/poc/isaac_launch_test.py   # expect markers 1-5; first launch ~5 min (shader compile)
```
Do not add `--dataset`: the data is already in place and matches `main`'s asset versions. The `torch-cluster` build failure during setup is expected and harmless (§9).

### 4.6 Rebuilding the policy envs and checkpoints (only if they break)

```bash
source /root/.local/bin/env; cd /workspace/code
git clone --recurse-submodules --branch behavior https://github.com/wensi-ai/openpi.git
cd openpi && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ..
git clone --recurse-submodules https://github.com/mli0603/openpi-comet.git
cd openpi-comet && GIT_LFS_SKIP_SMUDGE=1 uv sync && cd ..
# radio checkpoint (Google Drive; retry later if gdown reports a quota error)
pip install -q gdown "huggingface_hub[cli]"
mkdir -p /workspace/checkpoints/pi05_b1k_radio && cd /workspace/checkpoints/pi05_b1k_radio && gdown 1KojwNUz0HVwU3Ww2SVh3NKt-4asuI3y2   # then unzip
# Comet checkpoint
hf download sunshk/openpi_comet --include "pi05-b1kpt50-cs32/*" --local-dir /workspace/checkpoints/openpi_comet
```
Then recreate `src/openpi/configs/robots/poc.py` in openpi (code in §7.4) and `/workspace/poc.env` (§3). The full original sequence with its outputs is in runbook Step 2.

---

## 5. Using the PM Console

The sidebar always shows four things:
- the container state;
- the policy server (**ready** means it answers on port 8000);
- the sim server state;
- GPU memory in use.

The five pages are below.

### 5.1 Live

This is where you choose the scene, give the robot a command and watch it.

**Scene and command are two different things**

| | What it is | What changes it | Effect |
|---|---|---|---|
| **Scene** (1 · Scene) | the BEHAVIOR task loaded in the simulator: house, rooms, objects, robot start pose, and the BDDL goal | **Load this scene**: restarts the sim server (3–5 min) | decides what success and q_score measure |
| **Command** (2 · Command) | the text sent to π0.5 with every observation | typing, or picking a preset (a preset only fills the text box) | decides what the robot is told; never changes the scene or the goal |

So a run in `picking_up_trash` with the command "Go to the kitchen." is still scored on "the three cans are in the ash can". The blue banner at the top always names the loaded scene and its goal.

**Warnings at the top**

| Warning | Meaning | Button |
|---|---|---|
| "No policy server is running" | nothing answers on port 8000 | **Start** the prompt-aware π0.5 server |
| "The running policy server is the official serve_b1k.py…" | the server ignores typed commands | **Switch to the prompt-aware π0.5 server**: stops the official one, then starts the prompt-aware one with the same checkpoint |
| "The VLA is fine-tuned on turning_on_radio only…" | the loaded scene is not one the checkpoint learned | none; the command still reaches the model, but expect the radio behaviour |
| "Switching scene to …" | a scene change is in progress | none; the page follows it |

**If the sim server is not running**, the page offers to start it. You choose a scene (all 100 tasks of the 2026 challenge; the list shows each one's official command), a `public_test` instance index (0–19), and optionally **Load the whole house**. Loading takes 3–5 min. The page refreshes itself and shows the last lines of `sim_server.log` until the sim server answers.

**The view (left)**, refreshed every 0.7 s:
- **State:** `loading` → `idle` → `queued` → `running` → `stopping` → `idle`.
- **Step** (current / timeout) and **sim time** (steps ÷ 30).
- **The current command.**
- **The third-person camera** (large).
- **The three robot cameras** (small): head, left wrist, right wrist. These are exactly what π0.5 sees, at 224×224.

**1 · Scene (right, top)**
- **Scene (BEHAVIOR task):** all 100 tasks, each with the start of its official command (50 tasks have none published; their goal is BDDL only).
- **Instance index** (`public_test` 0–19) and **Load the whole house** (default off, like the official evaluator: only the task's rooms; on: every room, so commands can send the robot elsewhere; slower and not tested yet).
- **Load this scene** is enabled when the choice differs from what is loaded and no episode runs. It asks the running sim server to shut down, waits until the process has exited, then starts it with the new scene. The request is stored in `state.json` (`pending_sim`), so you can leave the page; the switch finishes the next time the Live page is open. If the old process hasn't exited after 2 min, a **Force-close** button appears.
- **Goal of <scene>** (expander): the BDDL goal that success is checked against.

**2 · Command (right)**
- **Preset**, in this order:
  - the loaded scene's official command;
  - the six POC commands (Step 3d); the three radio ones are marked "(written for turning_on_radio)" in other scenes;
  - Custom.

  Commands of other tasks are no longer offered: they name objects that are not in the loaded scene. To run another task, load its scene.
- **Command sent to the VLA:** editable text. The preset fills it; you can change it. If it differs from the scene's official command, an orange note says that success will still measure the scene's goal.
- **Run label:** free text stored with the run.
- **Record videos:** the robot-camera video at 30 fps and the third-person video at 15 fps.
- **▶ Run** starts an episode. It is disabled while one is running or the command is empty.
- **Change command** sends the current text during a run. The policy drops its planned actions and replans on its next step.
- **■ Stop** ends the run. It is recorded as a failure (`state: stopped`), and its JSON and videos are still written.
- **Last run** shows its id, success on the scene's goal, q_score and steps, and **plays its videos right there**, one tab each: *Third-person camera* (`follow.mp4`) and *Robot cameras* (the evaluator's video: wrist cameras left, head camera right). They appear by themselves when an episode ends. The players sit outside the 0.7 s live refresh, so playback isn't interrupted. After a sim restart, the newest finished run on disk is shown. The expander lists each command change with the step it happened at.

**The third-person camera panel**
- **Mode:** *follow* places the camera behind the robot by *distance* metres and at *height* metres above the floor. *Overhead* places it *height* metres above the robot, looking down.
- **Apply** re-aims it immediately, also between runs.
- **A grey picture** means the camera is inside a lamp, wall or ceiling. Lower the height or shorten the distance; the page shows a warning when this happens.
- **Defaults:** follow, 0.7 m behind, 2.1 m up.

**The Simulator session panel**
- **Reload the start pose** reloads the task instance and refreshes the view.
- **Stop the sim server** frees the GPU. (To change scene, use 1 · Scene instead.)

### 5.2 System

| Section | What you can do |
|---|---|
| Container | see its state; **Create** (if missing), **Start**, **Stop**. Stopping the container stops every server inside it |
| GPU | name, driver, memory used, utilisation |
| Policy server | state (stopped / loading / ready), whether it is prompt-aware, its full command line. Choose a checkpoint, then **Start** or **Stop** |
| Sim server | state, loaded scene and instance. When stopped: choose a scene, instance index and whole-house option, then **Start**. When running: **Stop** (scene changes are easier from Live → 1 · Scene) |
| Logs | view the last N lines of `sim_server.log`, `policy_server.log`, or the latest benchmark `eval.log` |
| Command log | every command the console ran in this browser session, with exit code and output. This is where you see exactly what each button did |

### 5.3 Benchmark

Runs BEHAVIOR's official evaluator (`python -m omnigibson.eval.eval`) unchanged, in the background.

**Before you start:**
- Stop the sim server first, so only one Isaac Sim uses the GPU.
- Make sure a policy server is ready.
- The evaluator sends no command, so the policy uses its default, which is the task's official command.

**The form:**
- **Task:** shows the official command and the timeout (1.5 × the mean human-demo length).
- **public_test instance indices:** each selected instance runs in its own parallel environment in one simulator.
- **Rollouts per instance**, **Write videos**, **Label.**

**While it runs:** the page shows the evaluator's command, a **Stop** button and the tail of `eval.log`. Results go to `outputs/console/bench/<timestamp>_<task>/`.

### 5.4 Results

Every result under `/workspace/outputs` in one place.

**Sources:**
- `console`: Live runs.
- `bench`: Benchmark runs.
- `manual`: runs started by hand in Step 3.

**Filters:** source, scene, and a text search over commands and labels.

**Columns that say what a number means:**
- `scene`: the BEHAVIOR task loaded in the simulator. `success` and `q_score` always measure its goal.
- `matches_goal`: `yes` if the policy got the scene's own command, `no` if it got something else. For `no`, success only says whether the robot happened to do the scene's task, not whether it obeyed; judge those runs from the videos.
- `goal`: the scene's official command (or "(BDDL goal only)").
- `policy` and `trained_on_scene`: the checkpoint, and whether it was fine-tuned on this scene's task.

**Success rate by scene, command used and policy:** runs, success rate, mean q_score and mean steps, grouped by scene × **command used** × matches_goal × policy × source.
- *Command used* is what the policy actually received.
- Runs sent to the official `serve_b1k.py`, and all benchmark runs, count under "(server default) <official command>", whatever was typed.

**Runs table:** select a row to see:
- the scene, the command used, and the typed command if it differs;
- success on the scene's goal, the policy, and the scene's BDDL goal;
- the run folder;
- a tab for each video;
- `run.json` / `bench.json`.

### 5.5 Terminals

Browser terminals on the gpu-host host. Each tab is a tmux session.

**Opening tabs:**
- **Open an existing session**, for example `persistentmemory` (the session from Step 1).
- **…or a new session**: type a name, then **Open**.

**Closing them:**
- **Close tab** hides the tab; the session keeps running.
- **Kill session** ends it.

Sessions survive closing the browser, but not a reboot. Inside a terminal, `docker exec -it persistent_memory bash` enters the container.

---

## 6. Workflows

### 6.1 Start of a session

1. Run the SSH tunnel (§4.2) and open http://localhost:8510.
2. Check the sidebar. If the console itself is down, run `~/pm_console/run.sh start` in an SSH shell.
3. **System → Policy server:** if it isn't ready, start "π0.5 · turning_on_radio checkpoint (prompt-aware)".
4. **System → Sim server:** if it isn't running, start it with the task you want. Wait for `idle`.

### 6.2 Step 3d: does π0.5 listen to language?

1. Load `turning_on_radio`, instance 0, in the sim server.
2. Make sure the Live page shows no yellow warning (prompt-aware server).
3. Run each POC preset once, with a label such as `3d`:
   - `do_nothing`, `go_kitchen` (most telling);
   - `radio_paraphrase`, `radio_abstract`;
   - `pick_radio`, `tidy_up`.
4. Watch whether the robot's **behaviour** changes with the command. Note for each run: did the base head for the radio, did it grasp, did anything prompt-specific happen?
5. If `do_nothing` and `go_kitchen` still go for the radio, this single-task checkpoint ignores language. Memory can then only reach it through navigation, which is the plan's assumption.

### 6.3 Measuring the real success rate (do before Steps 5–7)

1. Stop the sim server.
2. Go to **Benchmark**: task `turning_on_radio`, instances 0–4, 1 rollout.
3. Results shows the success rate.
4. Repeat for the Comet tasks once Comet is wired (Step 4).

Memory can only show an effect on tasks where the baseline is not 0%.

### 6.4 Switching task or checkpoint

- **Scene (task):** Live → 1 · Scene → choose it → **Load this scene** (3–5 min). Picking a command preset never changes the scene.
- **Checkpoint:** stop the policy server and start another one (System page). Only the radio checkpoint exists in the console today.

### 6.5 Getting videos onto your PC

Watch them on the Results page, or copy the run folders:
```powershell
scp -r gpu-host:/home/jk/docker/persistent_memory/workspace/outputs/console/runs/<run_id> $HOME\Documents\
```

### 6.6 Working by hand

Everything the console does can also be done in a terminal tab:
```bash
docker exec -it persistent_memory bash
source /root/miniconda3/etc/profile.d/conda.sh && conda activate behavior6     # simulator side
source /root/.local/bin/env && cd /workspace/code/openpi                        # policy side (uv run ...)
```
The System page's command log shows the exact commands the buttons use.

---

## 7. How it works inside

### 7.1 Sim server (`container/sim_server.py`)

**Startup:**

```
python -u sim_server.py --task-name turning_on_radio --instance-index 0 \
       --policy-port 8000 --policy-label "<text>"   [--mode public_test] [--max-steps N]
       [--http-port 8600] [--viewer-size 960x540] [--output-root /workspace/outputs/console/runs]
```

1. Starts the HTTP thread first, so the console can show `loading`.
2. Sets `gm.HEADLESS = True` and `gm.RENDER_VIEWER_CAMERA = True`; the viewer camera becomes the third-person camera.
3. Seeds everything with the evaluator's `DEFAULT_EVAL_SEED`.
4. Resolves the instance: `public_test` index 0 is instance id **301** for every task.
5. Builds the same config `omnigibson.eval.eval` builds:
   - `DefaultWrapper` (224×224 RGB + proprioception);
   - the bundled R1Pro config (robot name `robot_r1`);
   - `partial_scene_load: True`;
   - timeout = 1.5 × the mean human-demo length;
   - `num_envs: 1`.
6. Creates `BatchedEvaluator(cfg)`, which loads Isaac Sim, the house, the robot and the task.
7. Loads the instance once (`load_batch`) for the first picture, with `policy.reset` disabled for that call so it doesn't wait for a policy server. Then the state becomes `idle`.

**Main loop** (main thread; Isaac Sim must only be driven from it): takes commands from a queue that the HTTP thread fills.
- `run`: creates `runs/<YYYYmmdd_HHMMSS>_<task>_<instance>/` and writes `run.json` (state `running`). It sets the command, opens the follow-video writer, then calls `BatchedEvaluator.run([instance_id], write_video, video_path, metrics_dir)`. That is the evaluator's own episode, with its own reset, step loop, success check, result JSON and robot-camera video. Afterwards it finalises `run.json`.
- `preview`: reloads the instance.
- `refresh`: re-aims the camera and renders without stepping physics.
- `shutdown`: leaves the loop; the evaluator's exit shuts Isaac Sim down.

### 7.2 Live layer (`container/pm_live.py`)

- **`LiveState` (`LIVE`)** is shared between the HTTP thread and the main loop. It holds:
  - the state and message, the current command and the command log;
  - the Stop flag, the step and the max steps;
  - the latest JPEG frames, the camera settings and the run info.
- **`LivePolicy(WebsocketPolicy)`** is the evaluator's policy class with three additions. It must subclass `WebsocketPolicy`, because the evaluator checks `isinstance(policy, WebsocketPolicy)` for its first query and its deadlines. In `forward(obs)`:
  1. If Stop was pressed, it raises the evaluator's own `PolicyTimeoutError`. The evaluator ends the episode through its normal failure path, recording `failure_reason: policy_query_timeout`.
  2. Every 2nd step, it copies the head and wrist images into `LIVE.frames` as JPEG. It reads the third-person image, writes it to `follow.mp4`, and re-aims the camera for the next capture.
  3. It adds `obs["prompt"] = LIVE.prompt` to the request, then calls the normal websocket query.
- **`FollowCamera`**:
  - **Two-render lag:** a camera move reaches the rendered image only after two renders (OmniGibson's own note in `simulator.step`). So the camera is aimed at one capture and read at the next.
  - **Follow mode:** the eye is `distance` metres behind the robot's heading at `height`, looking 1 m ahead of the robot at 0.5 m.
  - **Overhead mode:** the eye is `height` metres above the robot, looking almost straight down.
  - **Output:** frames are resized to 960×540, and an image with a pixel standard deviation below 4 triggers the "inside an object" warning.

### 7.3 Prompt-aware policy server (`container/serve_b1k_prompt.py`)

It is identical to openpi's `scripts/b1k/serve_b1k.py`: same checkpoint loading, norm stats, `B1KPolicyWrapper` and websocket server. The one difference is `PromptB1KPolicyWrapper.act()`:
- It takes `prompt` out of the observation.
- If the prompt differs from the current one, it sets the new prompt and calls `reset()`, which drops the planned action chunk.
- It then runs the normal receding-horizon logic: π0.5 is queried for a chunk every 16 steps (`--action_horizon 16`), and one action is returned per step.
- A request without `prompt` uses the `--task` prompt, so the official evaluator behaves exactly as with `serve_b1k.py`.

The console starts it with:
```bash
cd /workspace/code/openpi && source /root/.local/bin/env && source /workspace/poc.env && \
XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 uv run python /workspace/code/poc/console/serve_b1k_prompt.py \
  --robot poc/R1Pro --task b1k/turning_on_radio --repo-id $REPO_ID_RADIO \
  --policy.config pi05_b1k --policy.dir $CKPT_RADIO --control_mode receding_horizon --action_horizon 16 --port 8000
```
`XLA_PYTHON_CLIENT_MEM_FRACTION=0.35` caps JAX at about 34 GB. The official 0.85 would leave Isaac Sim almost nothing on this single GPU. `container/test_prompt_wrapper.py` checks the wrapper with a fake model on the CPU.

### 7.4 The robot-name fix (`openpi/src/openpi/configs/robots/poc.py`)

openpi's official `b1k/R1Pro` entry reads observation keys `robot::proprio` and `robot::robot:<camera>::rgb`. BEHAVIOR's evaluator (v3.9.4 and `main`) names the robot `robot_r1` and sends `robot_r1::proprio`, so the official entry fails with `KeyError: 'robot::proprio'`. Comet's fork already uses `robot_r1`. The fix registers a copy under a new name:

```python
register_robot("poc/R1Pro", dataclasses.replace(R1Pro, name="robot_r1", observations={
    key: dataclasses.replace(cfg, obs_key=cfg.obs_key.replace("robot::robot:", "robot_r1::robot_r1:"))
    for key, cfg in R1Pro.observations.items()}))
```
Cameras, state indices and action layout are unchanged. openpi loads every `.py` file in `configs/robots/`, so no upstream file is edited.

### 7.5 What the evaluator and π0.5 exchange

| Item | Value |
|---|---|
| Observation | 3 RGB images, 224×224 (head `zed_link`, `left_realsense_link`, `right_realsense_link`), and 61-d proprioception |
| State given to π0.5 | 23-d, picked from proprioception: base velocity 3, torso 4, left arm 7, left gripper 1, right arm 7, right gripper 1 (each gripper's two fingers summed) |
| Action | 23-d: base velocity 3 (x, y, yaw), torso 4, left arm 7, left gripper 1, right arm 7, right gripper 1 |
| Control rate | 30 simulator steps per simulated second. Measured ≈ 7.8 steps per wall-clock second, with one websocket query per step |
| Timeout | 1.5 × mean human-demo length: `turning_on_radio` 3,224 steps (107 s); `picking_up_trash` 7,901 steps |
| Rooms loaded | only the task's rooms (`partial_scene_load`). `turning_on_radio`: living_room_0, kitchen_0, corridor_0, garden_0 |
| Instances | `public_test` = 20 fixed instances per task; index 0 → id 301 |
| Success | the task's BDDL goal (for the radio: toggled on) |

### 7.6 Wire protocol (port 8000)

- **Health:** HTTP `GET /healthz` returns 200 when the server is up. Both the evaluator and the console use it.
- **Encoding:** WebSocket messages are msgpack with numpy arrays (`__ndarray__` encoding; torch tensors are converted on the client).
- **Handshake:** on connect, the server sends its metadata. The client then sends `{"reset": true}` at each episode start, then one observation dict per step. The server replies `{"action": array(23), "server_timing": …}`.
- **Prompt:** the console's `LivePolicy` adds `"prompt": "<text>"` to every observation. Only `serve_b1k_prompt.py` reads it.

### 7.7 Sim server HTTP API (127.0.0.1:8600)

| Method and path | Body | Effect |
|---|---|---|
| `GET /status` | none | JSON: state, message, prompt, prompt log, step, max_steps, run_id, last_run, frame times, last_error, uptime, info (task, instance, policy), camera |
| `GET /frame/<name>.jpg` | none | latest JPEG; `name` = `follow`, `head`, `left_wrist`, `right_wrist` |
| `POST /run` | `{"prompt", "label", "video", "policy_server", "instance_index"?, "start"?}` | start an episode (409 if not idle, 400 if the prompt is empty). `instance_index` runs another `public_test` instance of the loaded task without reloading the scene; `start` sets the start condition and memory block (§7.9) |
| `POST /prompt` | `{"prompt"}` | change the command now |
| `POST /stop` | none | end the running episode |
| `POST /camera` | `{"mode", "distance", "height"}` | move the third-person camera (re-renders when idle) |
| `POST /preview` | none | reload the instance and refresh the view |
| `POST /shutdown` | none | close the simulator |

### 7.8 The console app (`~/pm_console`)

| File | Role |
|---|---|
| `run.sh` | Starts tmux session `pm-console` with two windows. **app**: `streamlit run app.py --server.address 127.0.0.1 --server.port 8510`. **ttyd**: `env -u TMUX bin/ttyd -i lo -p 7681 -W -a tmux new -A -s`, where the session name comes from the URL (`?arg=<name>`), so one port serves many terminals. `env -u TMUX` stops tmux from refusing to nest |
| `app.py` | page setup, navigation, sidebar status |
| `pm/config.py` | paths, ports, the container `docker run` command, the policy-server catalogue (`POLICIES`), process patterns |
| `pm/shell.py` | `run()` (host commands), `dexec()` (`docker exec [-d] persistent_memory bash -lc …`), `tail()`. Logs every action for the command log |
| `pm/services.py` | container state/start/stop/create, GPU, in-container processes (`pgrep`), policy status (`/healthz`), start/stop/switch policy, start/stop sim, start/stop benchmark, `deploy()` (`docker cp container/ → /workspace/code/poc/console/`), `state.json` |
| `pm/sim.py` | HTTP client for the sim server |
| `pm/prompts.py` | the 100 tasks (`task.jsonl`), 50 official commands (Comet's `task_mapping.json`), POC commands, the preset list |
| `pm/results.py` | scans the three result sources and works out the *command used* |
| `pm/ui.py` | small helpers that work across Streamlit versions |
| `views/*.py` | one file per page |
| `container/*.py` | sim server, live layer, prompt-aware server, its test |

### 7.9 Experiment layer (added 14 Nov): trace, start conditions, memory blocks, Comet, batch tools

**Trace (`container/pm_live.py: Tracer`).** Every Live run records, every 10 steps (⅓ s), from simulator ground truth:
- the robot base pose and its room (`scene.seg_map`);
- what each hand holds (assisted grasping);
- for every task object in the BDDL scope (floors and the agent excluded): its position, its distance to the robot base, and whether it projects inside the head-camera image ("in view" is geometric and ignores occlusion).

It is saved as `trace.jsonl` in the run folder. A summary goes to `run.json["trace_summary"]`: start/end pose and room, rooms visited, path length, total turn, objects grasped, and per object its start distance, start in view, min/end distance, max lift and first "reach" step. **Reach** = within 1.5 m of the base and in view; it is the plan's primary metric (Reach@T).

**Start conditions and memory blocks (`container/pm_memory.py`).** `POST /run {"start": {"mode", "target", "look_steps", "memory"}}`:

| mode | Plan code | What happens before π0.5 gets control |
|---|---|---|
| `default` | V-orig | nothing (benchmark start pose) |
| `face` | V0 | turned in place (teleport, before the first observation) to face the target; with `"face_with": [more task objects]` it faces the middle of all of them when they fit in `fit_deg` (default 70°), else the target alone (event `face_with` records spread and fit) |
| `away` | V1 | turned to face away (+180°); the target was never seen |
| `look_away` | V2 | faces the target for `look_steps` (60 = 2 s), then turns 180° with base velocity commands |
| `tour` | V3 / Step 6 | teleported to the most central free spot of each loaded room and turned 360° there; then placed in the loaded room farthest from the target, facing away |

At hand-over the controller asks the memory block where the target is. With an answer it turns the robot to face it. For `tour` it first follows an A* path on the traversability map, with holonomic base velocities, until ~1 m from the answer. Then π0.5 takes over. π0.5 never sees the memory: memory reaches it through navigation (plan §2).

| Block | What it stores | Answer |
|---|---|---|
| M0 | nothing | none: hand over where the robot stands |
| M5 (oracle) | nothing | the true target position (upper bound) |
| M4 (3D object map) | every task object the head camera sees (in the image AND the first thing a ray from the camera hits), with position, first/last seen and view count | the stored position, if the target was ever seen |

M4 uses ground-truth perception on purpose (plan §11), so it tests the memory structure, not a detector. It therefore equals M5 whenever the target was seen. The two differ only when the target was never seen or has moved since (probes B–D). M2 (keyframes + VLM) and M3 (Visual RAG) need a vision-language model that is not installed (§8). The run records `run.json["start"]` (mode, target, memory, `handover_step`, answer, events with steps, memory statistics). Metrics after hand-over are computed by `tools/analyze.py` from `trace.jsonl`, so the scripted phase is never credited.

**Comet server (`container/serve_comet_prompt.py`).** It serves the Openpi Comet checkpoint `pi05-b1kpt50-cs32` (π0.5 trained on the 50 BEHAVIOR-2025 tasks; config `pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k`, 32-step receding horizon) from the Comet venv, with the same prompt override as §7.3. Comet's own `serve_b1k.py` cannot run against BEHAVIOR `main`, for two reasons:
- It imports `omnigibson.learning`, which `main` renamed to `omnigibson.eval`, and the Comet venv has no omnigibson. A stand-in module provides `PROPRIOCEPTION_INDICES`, parsed from `main`'s `eval_utils.py` (the table is identical in `main` and v3.9.4).
- The websocket server is replaced by the openpi BEHAVIOR fork's `websocket_b1k_server.py`.

`container/test_policy_client.py --port N` sends fake evaluator observations to any policy server. Console key: `comet_pt50` (System → Checkpoint). The first query takes ~37 s (JAX compile).

**Batch tools (`~/pm_console/tools`, host venv).**

| Tool | Use |
|---|---|
| `batch.py plans/<name>.json [--dry-run]` | runs a plan's episodes one after another through the sim server, loading each scene in turn; resumes (finished labels are skipped); log `logs/batch_<name>.log`. Run labels: `<name> · <key> · r<k>` |
| `ctl.py reload-sim <task>` · `switch-policy <key>` · `check-start <prefix>` | restart the sim server (loads new container code), swap the policy server, verify that a run's start script ran |
| `analyze.py <prefix> [--T 60] [--csv f]` | per-run and per-condition table: success, q, Reach@T after hand-over, distances, grasp, lift, path, turn, end room, memory error |
| `pipeline.sh` | the overnight chain of 14 Nov: step3d → reload → smoke → step5 → step7 → smoke_tour → step6 → Comet → step4 (log `logs/pipeline.log`) |

Plans (`plans/*.json`): `step3d` (7 commands × 2, radio scene), `step4` (Comet, 5 tasks × instances 0–1), `step5` (V0/V1/V2 × M0 × instances 0–4), `step7` and `step7b` (V2 × M0/M5/M4 × instances 0–4), `step6` (tour × M0/M5/M4 × instances 0–2), `step7c` and `step6c` (the same memory with Comet), `probeB` (V2 with the radio moved to the floor while out of view: `"move_target": true`), `step3e` (Comet, the step3d commands on instance 302; `pipeline7.sh`), `step3f` (radio checkpoint control on 302; `pipeline8.sh`), `p1_inview` (Baseline Report point 1: Comet, five tasks × instances 0–1, `face` + `face_with`; `pipeline9.sh`), smoke tests. A plan may name its `"policy"`; run `tools/ctl.py switch-policy <key>` first (keys in `pm/config.py`: `pi05_radio`, `comet_pt50`).

**Start-position check.** `analyze.py` flags a run whose target starts more than 0.15 m from where it starts in the other runs of the same instance. It can only flag an instance that has several runs, so run it over all batches of a policy together (e.g. `analyze.py step3e step4 step7c step6c`), not one batch at a time.

**Evidence pack (`container/evidence.py` + `evidence.json`).** For each claim, copies the videos of its runs and draws keyframe sheets (third-person on top, robot cameras below, at start / hand-over / reach / grasp / end) into `/workspace/outputs/evidence/<claim>/`, plus `index.md` and `index.csv`. Run in the container (env `behavior6`): `python /workspace/code/poc/console/evidence.py /workspace/code/poc/console/evidence.json /workspace/outputs/evidence`.

### 7.10 Outputs (`/workspace/outputs`)

| Path | Written by | Contents |
|---|---|---|
| `console/runs/<run_id>/run.json` | sim server | run_id, source, task, mode, instance index and id, policy address and label, label, `policy_server`, prompt, `prompt_log` (step, prompt, time), started/ended, state (`done` / `stopped` / `error`), `wall_time_s`, `result` (the evaluator's result) |
| `console/runs/<run_id>/json/<task>_<id>_0.json` | evaluator | `success`, `q_score.final`, `steps`, `agent_distance` (base, left, right), `normalized_agent_distance`, `time` (`simulator_steps`, `simulator_time`, `normalized_time`), `failure_reason` (only on failure paths) |
| `console/runs/<run_id>/videos/` | evaluator + sim server | `<task>_<id>_0.mp4`: wrist cameras stacked on the left, head on the right, 672×448, 30 fps. `follow.mp4`: third-person, 960×540, 15 fps. Both H.264 |
| `console/bench/<id>/` | evaluator (Benchmark page) | `bench.json` (parameters), `eval.log`, `json/`, `videos/` |
| `console/logs/` | servers | `sim_server.log`, `policy_server.log` |
| `step3/<name>/`, `step3_*.log`, `step3c_summary.txt`, `step3b_setup.log` | manual Step 3 runs | as in the runbook |

---

## 8. Limitations and known issues

**GPU and performance**
- **Only one Isaac Sim at a time.** The console blocks Benchmark while the sim server runs, and the other way round. It does not stop you starting another Isaac Sim by hand in a terminal.
- **Measured GPU use:** π0.5/JAX ≈ 34 GB plus Isaac Sim ≈ 13 GB, out of 96 GB.
- **Episodes run slower than real time,** about 7.8 steps/s against the robot's 30 Hz. The radio timeout of 3,224 steps takes about 7 minutes.

**Models and tasks**
- **The radio checkpoint knows one task.** The prompt-aware server does deliver every typed command (`policy_server.log` logs each "Prompt changed"), but a single-task fine-tune has no learned behaviour for other commands or scenes. The 50 official commands become meaningful with Comet (Step 4, not wired yet; the checkpoint `pi05-b1kpt50-cs32` is downloaded).
- **No checker for free-text commands.** Success is BEHAVIOR's BDDL goal of the loaded scene. "Go to the kitchen" or "Tidy up the living room" have no automatic success measure; judge them from the videos.
- **Success rate not established yet:** 0 successes in 2 radio runs, both on instance 301.
- **Render shift:** π0.5 was trained on images rendered by Isaac Sim 5.1, and the POC runs Isaac Sim 6.0.1 (§10). Perception and navigation look intact; a hidden effect on success can't be ruled out until more instances are run.
- **Only the task's rooms are loaded** by default (`partial_scene_load`, like the official evaluator). The sim server's **Load the whole house** option (`--full-scene`) loads every room, for out-of-view tasks (Step 5); it has not been tested yet.
- **Switching scene** restarts the sim server (3–5 min).

**Live runs compared with official runs**
- Live runs use the evaluator's own episode logic, but you can change the command or stop them. They also render a third-person camera, which affects only speed, not physics or the robot's cameras.
- Their numbers are kept apart: `source` is `console`, not `bench`.
- Stop pressed while a run is still `queued` is ignored. Press Stop again once it shows `running`.

**Third-person camera**
- Indoors it can end up inside lamps, walls or the next room. Adjust distance and height; a warning shows when the picture is uniform.

**Security**
- The console and terminals listen on 127.0.0.1 only and have no login. Access is protected by SSH.
- **A terminal is a shell as `jk`, who is in the docker group, which is root-equivalent on this machine.**
- The policy server binds `0.0.0.0:8000` and the container uses the host network, so **anyone on the LAN can reach port 8000** (there is no host firewall).

**Host stability**
- **unattended-upgrades is on.** It already moved the driver from 595.91.07 to 595.99.02 on 11 Nov without asking. A future driver change could break Isaac Sim again. Consider `sudo apt-mark hold` on the NVIDIA driver packages; that is your decision.

**Not built or not working**
- **Live view through the Isaac Sim WebRTC client:** the stream started but no session was established (black screen). Parked; the console's third-person camera replaces it.
- **Comet checkpoint (Step 4)** and the **memory layer (Steps 6–7).**

**Small things**
- The command log is kept per browser session and is not saved.
- Files written by the container are owned by root. Edit them from inside the container if needed.
- The sim server's `policy_label` is set when it starts. The reliable per-run field is `policy_server` in `run.json`.
- The Streamlit pages were tested headless (Streamlit's AppTest) and by use. Buttons that change state were tested only by use.

---

## 9. Troubleshooting

| Symptom | Cause | Fix |
|---|---|---|
| Browser: "localhost refused to connect" | wrong port (8501) or the tunnel isn't running | open **http://localhost:8510**; restart the tunnel; on gpu-host run `~/pm_console/run.sh status` |
| Terminals tab blank | port 7681 not forwarded, or ttyd is down | forward 7681 too; `run.sh status`; `run.sh restart` |
| Live: "The sim server is not running" | not started, or still loading | start it; loading takes 3–5 min and the page refreshes itself |
| Yellow warning "official serve_b1k.py" | the server that ignores commands is on port 8000 | click **Switch to the prompt-aware π0.5 server** |
| Robot does the radio routine whatever you type | (1) official server, (2) wrong scene loaded, (3) checkpoint knows only the radio task | fix (1) with the switch button; (2) Live → 1 · Scene → Load this scene; (3) needs Comet |
| Picked a preset but the run is still in the old task | presets only fill the command box; the scene is set separately | Live → 1 · Scene → choose the task → **Load this scene** |
| "Switching scene…" never finishes | the old sim server didn't exit, or the Live page wasn't open when it did | open Live; after 2 min use **Force-close the old sim server**; or **Cancel the scene change** |
| Third-person picture grey | camera inside a lamp, wall or ceiling | Third-person camera: lower the height or shorten the distance, then Apply |
| ▶ Run greyed out | the sim server isn't `idle`, or the command is empty | wait or Stop; type a command |
| Benchmark button greyed out | the sim server is running, or no policy server is ready | stop the sim server; start the policy server |
| Policy server stays "loading" | checkpoint loading (1–2 min) or an error | System → Logs → `policy_server.log`; check GPU memory |
| `KeyError: 'robot::proprio'` in a server log | started with `--robot b1k/R1Pro` | use `--robot poc/R1Pro` (§7.4) |
| No `Eval summary` line after an official run | the evaluator's exit calls `og.shutdown()`, which ends the process first | normal: read `Total trials` / `Success rate` or the JSON |
| `[Error] … py stderr … gymnasium … Casting input x to numpy array` | a gymnasium warning that Isaac Sim's logger labels as an error | ignore |
| Setup: `Failed to build 'torch-cluster'` | no wheel for torch 2.11; optional, point-cloud policies only | ignore |
| `No module named warp` on `import omnigibson` | warp is only in the `[primitives]` extra | `pip install warp-lang==1.12.0` in `behavior6` |
| Isaac Sim segfault in `rtx.scenedb.plugin` at startup | Isaac Sim 5.1 with driver 595 (known issue on Blackwell) | use Isaac Sim 6.0.1 (`behavior6`); don't use the retired `behavior` env |
| First launch takes ~5 min | Isaac Sim compiles its shaders the first time | wait; later launches take ~30 s to "Welcome to OmniGibson" |
| Console down after a reboot | `run.sh` doesn't start at boot | `~/pm_console/run.sh start` |

---

## 10. Decisions and history

| Date | What happened | Decision |
|---|---|---|
| 23 Oct | POC scoped: inference only, about two weeks, RTX PRO 6000, Docker | — |
| 9 Nov | Simplified to one robot (R1Pro), one VLA (π0.5) and memory as the only variable, on BEHAVIOR-1K | plan in `VLA-Memory-POC-Plan.md` |
| 10 Nov | Container built; BEHAVIOR v3.9.4 (Isaac Sim 5.1) installed; data and checkpoints downloaded. v3.9.3-post2 failed (moving LeRobot branch needs Python 3.12) | use v3.9.4; `pip install warp-lang` |
| 11 Nov | Isaac Sim 5.1 segfaults at the first RTX frame with driver 595 (NVIDIA: known 595-branch issue on Blackwell; fix is R580) | **you kept 595** (needed for Isaac Sim 6.1 data collection) |
| 11 Nov | BEHAVIOR `main` had merged Isaac Sim 6.0 (#2313, 30 Oct). It accepts only 6.0.1, which NVIDIA validated on 595.58.03 | moved to `main` @ b544acb + Isaac Sim 6.0.1 in a new env `behavior6`; data reused; 6.1 is refused by `main` |
| 11 Nov | openpi's R1Pro config expects robot name `robot`, the evaluator sends `robot_r1` | `poc/R1Pro` config (§7.4) |
| 11 Nov | WebRTC live view black (two attempts) | parked; build a Streamlit console instead |
| 11 Nov | Baseline 3c: navigated to the radio and grasped it, never switched it on (timeout) | measure on more instances before Steps 5–7 |
| 11–12 Nov | PM Console built and tested: sim server, live layer, prompt-aware server, camera fix | console is the entry point from now on |
| 12 Nov | Results page groups by *command used*; switch button for the policy server; "(other scene)" presets | avoids mistaking ignored commands for real ones |
| 13 Nov | Picking a preset looked like it should change the task, but the scene stayed `picking_up_trash` (the policy log showed each command did arrive) | Live split into **1 · Scene** (with Load this scene) and **2 · Command**; other-scene presets removed; Results shows `scene`, `matches_goal`, `goal`, `policy`, `trained_on_scene`; `--full-scene` option |
| 13 Nov | Videos were only on the Results page | Live plays the last run's videos under **Last run** (tabs: third-person, robot cameras) |
| 14 Nov | Steps 3d–8 run unattended (six pipelines, ~110 episodes); bugs found and fixed on the way: Comet batch dimension, tour path to furniture, grasp surviving the reset, reload racing an open Live page | results, conclusions and evidence pack in the Knowledge Wiki |
| 15 Nov | Probe B analysed (stale object map slower than no memory); claim C12 added; evidence sheets showed Comet runs as "radio checkpoint" (the sim server's start-up label) | `evidence.py` and `pm/results.py` read the per-run `policy_server`; pack rebuilt (12 claims, 27 runs) and copied to the PC |
| 17 Nov | Comet language test (step3e, 14 runs) and radio-checkpoint control on the same instance (step3f, 3 runs). Analysing all Comet batches together flagged Step 4's radio success on instance 302: it started with the radio carried over from the previous episode (the reset bug of 14 Nov) | run excluded; claims C5, C6, C7 corrected, C13 added; claim-sheet text wrapped by pixel width; pack rebuilt (13 claims, 32 runs) and copied to the PC; Final Report written |
| 18 Nov | Baseline Report started (four points). Point 1: `face_with` start option, plan `p1_inview` (10 runs, pipeline 9, 13:22–15:50) | 0/10 tasks completed with the objects in view; first object reached 10/10, picked up 4/10; evidence pack `evidence_baseline` (5 claims, 10 combined videos) embedded in the report |

---

## 11. Reference

### Commands

```bash
# host
~/pm_console/run.sh start|stop|restart|status
tmux attach -t pm-console                      # the app and ttyd windows
docker exec -it persistent_memory bash
nvidia-smi
# inside the container
source /root/miniconda3/etc/profile.d/conda.sh && conda activate behavior6
source /root/.local/bin/env && cd /workspace/code/openpi && uv run python ...
pgrep -af "sim_server|serve_b1k|omnigibson.eval"
curl -s http://127.0.0.1:8600/status          # sim server state
curl -s http://127.0.0.1:8000/healthz         # policy server up?
```
```powershell
# your PC
ssh -N -L 8510:localhost:8510 -L 7681:localhost:7681 gpu-host
scp -r gpu-host:/home/jk/docker/persistent_memory/workspace/outputs/console/runs/<run_id> $HOME\Documents\
```

### Logs

| Log | Where (host path) |
|---|---|
| Console app | `~/pm_console/logs/app.log` |
| ttyd | `~/pm_console/logs/ttyd.log` |
| Sim server | `/home/jk/docker/persistent_memory/workspace/outputs/console/logs/sim_server.log` |
| Policy server | `…/outputs/console/logs/policy_server.log` |
| Benchmark run | `…/outputs/console/bench/<id>/eval.log` |
| Isaac Sim (Kit) | `…/workspace/code/BEHAVIOR-1K/OmniGibson/appdata/local/logs/Kit/OmniGibson/3.9/kit_*.log` |

### Documents and links

- Plan: `Documents\VLA-Memory-POC-Plan.md`
- Runbook (every command and result, step by step): `Documents\VLA-Memory-POC-Runbook.md`
- This handbook: `Documents\VLA-Memory-POC-Handbook.md`, also at `~/pm_console/docs/HANDBOOK.md` on gpu-host
- Console README: `~/pm_console/README.md`
- Architecture diagram: https://sanajayakrishna.github.io/vla-memory-poc/console.html#architecture
- BEHAVIOR challenge docs (in the repo): `/workspace/code/BEHAVIOR-1K/docs/challenge/` (`evaluation.md`, `baselines.md`)
