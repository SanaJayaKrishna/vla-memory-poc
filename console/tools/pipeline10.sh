#!/usr/bin/env bash
# Tenth run (18 Nov): can Comet finish the point-1 tasks on its own training instances? (plans/p1_train.json)
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline10.log) 2>&1
say() { echo "$(date '+%F %T') pipeline10: $*"; }
$PY tools/ctl.py reload-sim turning_on_radio || { say "sim reload failed"; exit 1; }
$PY tools/batch.py plans/p1_train.json
say "all done"
