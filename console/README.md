# PM Console

> Full documentation (setup, recovery, every page, internals, limitations, troubleshooting): [docs/HANDBOOK.md](docs/HANDBOOK.md).

One entry point for the VLA + memory POC on **gpu-host**. It does five things:
- starts and stops the `persistent_memory` container;
- gives you browser terminals attached to tmux;
- runs π0.5 on a BEHAVIOR task while you watch the robot live and type or pick its command;
- runs the official benchmark;
- collects every result and video in one table.

## Install (once, on the gpu-host host)

```bash
cd ~/pm_console
python3 -m venv .venv
.venv/bin/pip install --upgrade pip
.venv/bin/pip install -r requirements.txt
curl -L -o bin/ttyd https://github.com/tsl0922/ttyd/releases/download/1.7.7/ttyd.x86_64 && chmod +x bin/ttyd
bin/ttyd --version
chmod +x run.sh
```

## Start and open

```bash
~/pm_console/run.sh start      # also: stop | restart | status
```

**How to open it.** The app (port 8510) and the terminals (port 7681) listen on **127.0.0.1 only**. A terminal here is a shell as `jk`, which is in the docker group, so nothing is exposed to the network. From your PC, open an SSH tunnel and browse to http://localhost:8510:

```powershell
ssh -N -L 8510:localhost:8510 -L 7681:localhost:7681 gpu-host
```

Alternatively, in VS Code connected to gpu-host, go to the Ports tab and choose Forward a Port for 8510 and 7681.

## Pages

| Page | What it does |
|---|---|
| **Live** | **1 · Scene:** choose the BEHAVIOR task to load (house, objects, start pose, and the goal success is checked against) and press **Load this scene**. **2 · Command:** the text sent to π0.5; presets only fill it. Live third-person camera plus the three robot cameras. Buttons: Run, Change command (during a run), Stop. Camera mode: follow or overhead. |
| **System** | Container create/start/stop, GPU, policy server (choose a checkpoint), sim server (choose a task and instance), logs, and the exact command behind each button. |
| **Benchmark** | Runs `python -m omnigibson.eval.eval` unchanged on chosen `public_test` instances. |
| **Results** | Every run in one table: console runs, benchmark runs and the manual Step 3 runs. Shows the scene, the command used, whether it matched the scene's goal, the policy, success rate, and each run's videos and JSON. |
| **Terminals** | Browser terminals, one tab per tmux session (the existing `persistentmemory` session, or new ones). They keep running when you close the page. |

## How it works

```
browser ──SSH tunnel──> Streamlit app (host, :8510) ──docker exec / docker cp──> container persistent_memory
                        ttyd (host, :7681) -> tmux sessions                         ├─ sim server     (behavior6, :8600)
                                                                                    └─ policy server  (openpi uv env, :8000)
```

**`container/sim_server.py`**, the sim server:
- **Setup:** it builds the environment with BEHAVIOR's own `BatchedEvaluator`, with the same robot config, wrapper, `public_test` split, seed and timeout as `omnigibson.eval.eval`. It keeps the scene loaded, so episodes start in seconds instead of minutes.
- **Episodes:** each episode runs through `BatchedEvaluator.run()`, so success, q_score and the result JSON are the evaluator's own.
- **The only change** is the policy class, `container/pm_live.py:LivePolicy`, a subclass of the evaluator's `WebsocketPolicy`. It does three things:
  - copies camera frames for the live view;
  - adds the current command as `obs["prompt"]`;
  - raises the evaluator's own `PolicyTimeoutError` when you press Stop, so the run is recorded as a failure through the normal path.

**`container/serve_b1k_prompt.py`**, the policy server: openpi's `serve_b1k.py` plus one wrapper subclass that reads `obs["prompt"]`. When the command changes, it drops the planned action chunk, so the robot replans on its next step. Without a `prompt` key it behaves exactly like `serve_b1k.py`, so official benchmark runs are unaffected. Test: `container/test_prompt_wrapper.py`.

**Deployment:** the app copies `container/` into `/workspace/code/poc/console/` each time it starts a server.

**Outputs** go to `/workspace/outputs/console/`:
- `runs/<run_id>/` holds `run.json` (command, command changes, result), `json/` and `videos/`. `follow.mp4` is the third-person view; the other video shows the robot cameras.
- `bench/<id>/` holds `bench.json`, `eval.log`, `json/` and `videos/`.
- `logs/` holds the server logs.

## Limits

- **One Isaac Sim at a time on the GPU:** while the sim server is up, Benchmark is blocked, and the other way round.
- **Switching tasks** means restarting the sim server, which loads a new scene in 3–5 minutes.
- **The radio checkpoint** knows only `turning_on_radio`. The 50 benchmark commands (from openpi-comet's `scripts/task_mapping.json`) become meaningful with the Comet checkpoint (Step 4).
- **Live (console) runs and official benchmark runs are kept apart** (`source` column in Results). Console runs use the official episode logic, but they can change the command and be stopped by hand.
