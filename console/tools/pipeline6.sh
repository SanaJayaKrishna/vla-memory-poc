#!/usr/bin/env bash
# Sixth run (14 Nov evening): probe B (target moved while out of view), radio checkpoint.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline6.log) 2>&1
say() { echo "$(date '+%F %T') pipeline6: $*"; }
$PY tools/ctl.py reload-sim turning_on_radio || { say "reload failed"; exit 1; }
$PY tools/batch.py plans/probeB.json
say "all done"
