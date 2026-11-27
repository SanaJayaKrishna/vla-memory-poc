#!/usr/bin/env bash
# Fifth run (14 Nov): the radio-checkpoint work that pipelines 2 and 3 skipped (scene reload raced an open Live page).
#   tour smoke test -> Step 6 (tour x M0/M5/M4) -> Step 7 repeat (V2 x M0/M5/M4 + rerun)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline5.log) 2>&1
say() { echo "$(date '+%F %T') pipeline5: $*"; }
say "waiting for pipeline4"
until grep -qE "pipeline4: (all done|.*did not start)" logs/pipeline4.log 2>/dev/null; do sleep 30; done
$PY tools/ctl.py switch-policy pi05_radio || { say "radio server did not start"; exit 1; }
$PY tools/batch.py plans/smoke_tour2.json
if $PY tools/ctl.py check-start smoke_tour2; then
  $PY tools/batch.py plans/step6.json
else
  say "tour script check failed: step 6 skipped"
fi
$PY tools/batch.py plans/step7b.json
say "all done"
