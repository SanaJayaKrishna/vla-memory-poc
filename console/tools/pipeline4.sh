#!/usr/bin/env bash
# Fourth run (14 Nov): after pipeline3, the same memory blocks with Comet (property A, and a policy that can succeed).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline4.log) 2>&1
say() { echo "$(date '+%F %T') pipeline4: $*"; }
say "waiting for pipeline3"
until grep -qE "pipeline3: all done" logs/pipeline3.log 2>/dev/null; do sleep 30; done
$PY tools/ctl.py switch-policy comet_pt50 || { say "Comet did not start"; exit 1; }
$PY tools/batch.py plans/step7c.json
$PY tools/batch.py plans/step6c.json
say "all done"
