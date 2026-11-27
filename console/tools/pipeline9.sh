#!/usr/bin/env bash
# Ninth run (18 Nov): baseline report point 1 - five in-view tasks with Comet (plans/p1_inview.json).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline9.log) 2>&1
say() { echo "$(date '+%F %T') pipeline9: $*"; }
$PY tools/ctl.py switch-policy comet_pt50 || { say "Comet did not start"; exit 1; }
$PY tools/ctl.py reload-sim hanging_pictures || { say "sim reload failed"; exit 1; }
$PY tools/batch.py plans/p1_inview.json
say "all done"
