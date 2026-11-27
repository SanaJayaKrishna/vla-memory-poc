# console/tests/

Offline tests of the start controller and the memory blocks in
[`../container/pm_memory.py`](../container/pm_memory.py), with a fake robot, fake objects and a fake camera: no
simulator and no GPU. They stub the OmniGibson modules and need a Python with torch and numpy, for example the
container's `behavior6` environment.

| Test | What it checks |
|---|---|
| `test_start.py` | Start conditions `face`, `away` and `look_away` with no memory (M0), the oracle (M5) and the object map (M4): the hand-over step, the final heading, the memory's answer, and that the object map recorded the target over several views |
| `test_tour.py` | The house tour (V3) in a fake two-room house: without memory the robot is handed over facing away; with M5 or M4 it is driven back along a planned path to within 1 m of the target, facing it |
| `test_probe_b.py` | Probe B: the target is moved 3.16 m while the robot faces away. The object map answers the old place (error 3.16 m), the oracle the new one, no memory nothing |

Run them from this folder inside the container (the repository cloned at `/workspace/code/vla-memory-poc`):

```bash
cd /workspace/code/vla-memory-poc/console/tests
PY=/root/miniconda3/envs/behavior6/bin/python
$PY test_start.py ../container                  # ends with: START CONTROLLER TESTS PASS
$PY test_tour.py ../container test_start.py     # ends with: TOUR TESTS PASS
$PY test_probe_b.py ../container test_start.py  # ends with: PROBE B TESTS PASS
```

The first argument is the folder that holds `pm_memory.py` (and `pm_live.py`, which it imports); `test_tour.py`
and `test_probe_b.py` reuse the stubs and fakes defined in `test_start.py`.

Last run on 27 Nov 2026 against the code in this repository: all three pass. They cover the phase-1 start
modes. The point 2 relocation and the point 3 chains have no offline tests; they were checked with gate runs in
the simulator (plans `p3_gate`, `smoke*`).

Related checks in `../container/`: `test_prompt_wrapper.py` (the prompt-aware policy wrapper with a fake model)
and `test_policy_client.py` (fake observations against a running policy server); see the website's PM Console →
Debug section.
