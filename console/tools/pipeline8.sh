#!/usr/bin/env bash
# Eighth run (17 Nov): control for step3e - radio checkpoint on the same instance (302).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline8.log) 2>&1
say() { echo "$(date '+%F %T') pipeline8: $*"; }
$PY tools/ctl.py switch-policy pi05_radio || { say "radio checkpoint did not start"; exit 1; }
$PY tools/batch.py plans/step3f.json
say "all done"
