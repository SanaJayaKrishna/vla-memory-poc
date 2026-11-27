# analysis/

One-off scripts written during the POC for checks, figures and diagnoses. Each was run on the POC workstation
to answer one question; paths inside them are as on that machine (`/workspace/...` is inside the container,
`/home/jk/docker/persistent_memory/workspace/...` is the same folder seen from the host). Adjust them before reuse.

The analysis tools used for every experiment are in [`console/tools/`](../console/tools) (`analyze.py`,
`p2_compare.py`, `p3_compare.py`, `tripod_map.py`, video helpers) and the evidence builder is
[`console/container/evidence.py`](../console/container/evidence.py).

| Script | What it answered | Run (as in the POC) | Output |
|---|---|---|---|
| `placements.py` | Where did each point-1 task object stand in the 300 training instances, and how far are test instances 301/302 from them? This is the evidence for the "no habit" rule: test placements sit 0–0.21 m from training ones. | host, Python with numpy | a table on screen and `/tmp/placements.json`; [`console/container/placements.json`](../console/container/placements.json), which the relocation and the evidence builder read, is this output trimmed to `mean` and `xy` (the 300 positions per object are identical) |
| `lower_map.py` | Why did a relocation land in the garden? Draws the lower house: rooms, free floor, the robot's start, the poster's usual and relocated spots, the pass point and what is reachable. It exposed the scrambled room filter (OmniGibson's `world_to_map` flips a batch's point order). | container, `behavior6` | `/workspace/outputs/lower_map_debug.png` (shown under Problems on the website) |
| `reloc_dbg.py` | Offline replay of the relocation (`pm_memory._relocate`) for the tripod scene, no simulator: which filter step removes every candidate spot? | container, `behavior6`: `python reloc_dbg.py <robot_x> <robot_y>` | counts per filter step |
| `reloc_dbg2.py` | The same with the room filter (bedroom_0 only) | as above | counts per room |
| `cmp_proprio.py` | Training check: do BEHAVIOR v3.7.2's and `main`'s `PROPRIOCEPTION_INDICES` for R1Pro agree? (The 2025 demos use v3.7.2's 256-d state; `main` uses a 61-d proprio.) | container, `behavior6`; expects v3.7.2's `eval_utils.py` at `/tmp/eval_utils_372.py`, which is identical to [`console/container/og_shim/omnigibson/learning/utils/eval_utils.py`](../console/container/og_shim/omnigibson/learning/utils/eval_utils.py) | a table on screen |
| `p1_train_scan.py` | Point 1 on training instances (plan `p1_train`): per run, did the robot reach, grasp and lift each object? | host, Python | a summary per run |
| `clip_rescore.py` | Why did the picture memory (M3) fail? Re-scores an M3 run's head-camera frames with CLIP and ranks the frames of the C#1 look. | container, openpi venv, with the CLIP service running (`console/tools/clip_start.sh`) | ranks on screen; optional side-by-side figure |

`clip_rescore.py` was first run as inline commands on 19 Nov 2026 and saved as a file afterwards. Re-run on
27 Nov 2026 on run `20261119_165512_turning_on_radio_301`, it gives the reported result: 159 frames, the C#1
poster frames ranked 126–156, the top frame at step 1380 (the radio in the gripper during C#2).
