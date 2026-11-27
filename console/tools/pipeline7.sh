#!/usr/bin/env bash
# Seventh run (17 Nov): Step 3 completion - the Step 3d commands with Comet (multi-task policy).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline7.log) 2>&1
say() { echo "$(date '+%F %T') pipeline7: $*"; }
$PY tools/ctl.py switch-policy comet_pt50 || { say "Comet did not start"; exit 1; }
$PY tools/batch.py plans/step3e.json
say "all done"
