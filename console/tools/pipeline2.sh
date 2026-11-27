#!/usr/bin/env bash
# Second unattended run (14 Nov morning), after fixing Comet's batched observations and the tour's path planning:
#   Step 4 (Comet, five tasks) -> radio checkpoint -> reload the radio scene (new pm_memory.py) -> tour smoke test -> Step 6
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline2.log) 2>&1
say() { echo "$(date '+%F %T') pipeline2: $*"; }

$PY tools/batch.py plans/step4.json
$PY tools/ctl.py switch-policy pi05_radio || { say "radio server did not start"; exit 1; }
$PY tools/ctl.py reload-sim turning_on_radio || { say "reload failed"; exit 1; }
$PY tools/batch.py plans/smoke_tour2.json
if $PY tools/ctl.py check-start smoke_tour2; then
  $PY tools/batch.py plans/step6.json
else
  say "tour script check failed: step 6 skipped"
fi
say "all done"
