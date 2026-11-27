#!/usr/bin/env bash
# Eleventh run (19 Nov): baseline report point 2 - the five tasks out of view, no memory (plans/p2_outview.json).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline11.log) 2>&1
say() { echo "$(date '+%F %T') pipeline11: $*"; }
$PY tools/ctl.py reload-sim clean_a_trumpet || { say "sim reload failed"; exit 1; }
$PY tools/batch.py plans/p2_outview.json
say "all done"
