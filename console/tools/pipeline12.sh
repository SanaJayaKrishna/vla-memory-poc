#!/usr/bin/env bash
# Twelfth run (19 Nov): point 2, fair version - target moved off its training places (plans/p2_moved.json).
# Waits for pipeline 11 (p2_outview, objects in their usual places) to finish first.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline12.log) 2>&1
say() { echo "$(date '+%F %T') pipeline12: $*"; }
say "waiting for pipeline 11"
while tmux has-session -t pm-pipeline11 2>/dev/null; do sleep 30; done
$PY tools/batch.py plans/p2_moved.json
say "all done"
