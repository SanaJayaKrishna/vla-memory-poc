#!/usr/bin/env bash
# Third run (14 Nov): after pipeline2, a second repeat of the Step 7 memory comparison (radio checkpoint).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline3.log) 2>&1
say() { echo "$(date '+%F %T') pipeline3: $*"; }
say "waiting for pipeline2"
until grep -qE "pipeline2: (all done|.*failed|.*did not start)" logs/pipeline2.log 2>/dev/null; do sleep 30; done
$PY tools/ctl.py switch-policy pi05_radio >/dev/null 2>&1 || true  # no-op if already running
$PY tools/batch.py plans/step7b.json
say "all done"
