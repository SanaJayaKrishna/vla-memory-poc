#!/usr/bin/env bash
# Check the built vla-memory-poc image before pushing it.
#   T0  every copied component matches its source (file count + bytes)
#   T1  behavior6 env: torch sees the GPU, omnigibson/bddl import from the baked-in code
#   T2  openpi venv and T3 openpi-comet venv: jax sees the GPU, openpi imports
#   T4  Isaac Sim actually launches (og.launch) with the BEHAVIOR data mounted read-only
# Never mounts anything writable from the POC folders; outputs go to a throwaway dir.
set -uo pipefail

PM_ROOT=${PM_ROOT:-/home/jk/docker/persistent_memory}
IMG=${IMG:-sanajayakrishna/vla-memory-poc-full:v1}
SP=/root/miniconda3/envs/behavior6/lib/python3.12/site-packages
OUT=/tmp/vmp_test_outputs; mkdir -p "$OUT"
fail=0
log() { echo "[$(date '+%F %T')] $*"; }
check() { local name=$1; shift; log "$name: start"; if "$@"; then log "$name: PASS"; else log "$name: FAIL"; fail=1; fi; }

t0() {
  docker run --rm --network none -e SP="$SP" \
    -v "$PM_ROOT/root_home:/src/root:ro" -v "$PM_ROOT/workspace:/src/ws:ro" "$IMG" bash -s <<'EOS'
bad=0
tally() {  # tally <dir> [prune-expression...] -> "<entries> <bytes>"
  local dir=$1; shift
  if [ $# -gt 0 ]; then (cd "$dir" && find . \( "$@" \) -prune -o -printf '%s\n')
  else (cd "$dir" && find . -printf '%s\n'); fi | awk '{n++; b+=$1} END {print n, b}'
}
cmp() {  # cmp <label> <src> <dst> [prune-expression...]
  local label=$1 src=$2 dst=$3; shift 3
  local s d
  s=$(tally "$src" "$@"); d=$(tally "$dst" "$@")
  if [ "$s" = "$d" ]; then echo "  ok   $label  entries,bytes = $s"; else echo "  DIFF $label  src=$s  image=$d"; bad=1; fi
}
cmp behavior6    /src/root/miniconda3/envs/behavior6 /root/miniconda3/envs/behavior6
cmp uv_python    /src/root/.local/share/uv/python    /root/.local/share/uv/python
cmp BEHAVIOR-1K  /src/ws/code/BEHAVIOR-1K  /workspace/code/BEHAVIOR-1K -path ./OmniGibson/appdata/local
cmp openpi       /src/ws/code/openpi       /workspace/code/openpi
cmp openpi-comet /src/ws/code/openpi-comet /workspace/code/openpi-comet
cmp poc          /src/ws/code/poc          /workspace/code/poc -name __pycache__
exit $bad
EOS
}

run_gpu() {  # run_gpu <bash script>
  docker run --rm --gpus all --network host \
    -e XLA_PYTHON_CLIENT_PREALLOCATE=false \
    -v "$PM_ROOT/workspace/data:/workspace/data:ro" \
    -v "$PM_ROOT/workspace/checkpoints:/workspace/checkpoints:ro" \
    -v "$OUT:/workspace/outputs" "$IMG" bash -c "$1"
}

t1() { run_gpu '/root/miniconda3/envs/behavior6/bin/python -c "
import torch, omnigibson, bddl
print(\"torch\", torch.__version__, \"cuda\", torch.cuda.is_available(), torch.cuda.get_device_name(0))
print(\"omnigibson\", omnigibson.__file__)
assert torch.cuda.is_available() and omnigibson.__file__.startswith(\"/workspace/code/BEHAVIOR-1K/\")
"'; }

t_venv() { run_gpu "cd /workspace/code/$1 && .venv/bin/python -c \"
import jax, openpi, openpi_client
print('jax', jax.__version__, jax.devices())
print('openpi', openpi.__file__)
assert jax.devices()[0].platform == 'gpu' and openpi.__file__.startswith('/workspace/code/$1/')
\""; }

t4() { run_gpu 'cd /workspace && timeout 1500 /root/miniconda3/envs/behavior6/bin/python -c "
import omnigibson as og
og.launch()
print(\"LAUNCH_OK\", flush=True)
og.shutdown()
" 2>&1 | tail -25 | tee /tmp/t4.log; grep -q LAUNCH_OK /tmp/t4.log'; }

log "testing $IMG"
docker image inspect "$IMG" --format 'image {{.Id}} size {{.Size}}' || exit 1
check "T0 copy check" t0
check "T1 behavior6 env" t1
check "T2 openpi venv" t_venv openpi
check "T3 openpi-comet venv" t_venv openpi-comet
check "T4 Isaac Sim launch" t4
rm -rf "$OUT"
if [ $fail = 0 ]; then echo TEST_OK; else echo TEST_FAILED; exit 1; fi
