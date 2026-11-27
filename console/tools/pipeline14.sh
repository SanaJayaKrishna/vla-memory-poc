#!/usr/bin/env bash
# Fourteenth run (19 Nov): point 2 control - moved object, in view at hand-over (plans/p2_moved_inview.json).
# Waits for pipeline 13 (tripod re-runs of p2_moved) to finish first.
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline14.log) 2>&1
say() { echo "$(date "+%F %T") pipeline14: $*"; }
say "waiting for pipeline 13"
while tmux has-session -t pm-pipeline13 2>/dev/null; do sleep 30; done
$PY tools/batch.py plans/p2_moved_inview.json
say "all done"
