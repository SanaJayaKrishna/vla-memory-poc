#!/usr/bin/env bash
# POC steps 5, 7, 6 and 4, unattended, after the Step 3d batch (run in tmux: tmux new -d -s pm-pipeline tools/pipeline.sh).
#   1. wait for "end step3d" in logs/batch_step3d.log
#   2. restart the sim server on the radio scene, so it loads the start/memory code (container/pm_memory.py)
#   3. smoke test: one V2 + M5 run, then check that the start script ran (stops here if not)
#   4. Step 5 (V0/V1/V2 without memory) and Step 7 (V2 with M5 and M4), radio checkpoint
#   5. smoke test of the house tour, then Step 6 (tour, then start in another room; M0/M5/M4)
#   6. switch the policy server to Comet and run Step 4 (five tasks)
# Progress: logs/pipeline.log and the batch logs. Stop with: tmux kill-session -t pm-pipeline (then Stop on the Live page).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline.log) 2>&1
say() { echo "$(date '+%F %T') pipeline: $*"; }

say "waiting for step3d to end"
until grep -q "end step3d" logs/batch_step3d.log 2>/dev/null; do sleep 30; done
say "step3d ended"

$PY tools/ctl.py reload-sim turning_on_radio || { say "reload failed"; exit 1; }
$PY tools/batch.py plans/smoke.json
$PY tools/ctl.py check-start smoke || { say "start script check failed: steps 5/7 not run"; exit 1; }

$PY tools/batch.py plans/step5.json
$PY tools/batch.py plans/step7.json

$PY tools/batch.py plans/smoke_tour.json
if $PY tools/ctl.py check-start smoke_tour; then
  $PY tools/batch.py plans/step6.json
else
  say "tour script check failed: step 6 skipped"
fi

$PY tools/ctl.py switch-policy comet_pt50 || { say "Comet did not start: step 4 not run"; exit 1; }
$PY tools/batch.py plans/step4.json
say "all done"
