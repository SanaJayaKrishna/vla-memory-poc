#!/usr/bin/env bash
# Thirteenth run (19 Nov): re-run of the two tripod runs of p2_moved (relocation fallback fixed).
set -uo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python
exec > >(tee -a logs/pipeline13.log) 2>&1
say() { echo "$(date "+%F %T") pipeline13: $*"; }
$PY tools/batch.py plans/p2_moved_tripod.json
say "all done"
