#!/usr/bin/env bash
# Build the vla-memory-poc Docker image from the persistent_memory container's mounted folders.
#
# The persistent_memory image is only the OS layer; conda, Isaac Sim, BEHAVIOR-1K, openpi and the
# POC code live in bind-mounted folders, which `docker commit` leaves out. This script copies the
# runnable software into a new image, one component per layer (each <= ~9 GB uncompressed), so a
# dropped upload only restarts one layer.
#
# Left out on purpose: BEHAVIOR data (license: users download it themselves), checkpoints,
# outputs, caches (uv/pip/HF, Isaac Sim shader cache), the retired `behavior` env, shell history.
# Mount data/checkpoints/outputs at run time (see IMAGE_INFO inside the image).
#
# Re-runnable: a layer whose image tag vmp-build:<name> already exists is skipped.
set -euo pipefail

PM_ROOT=${PM_ROOT:-/home/jk/docker/persistent_memory}
REPO=${REPO:-sanajayakrishna/vla-memory-poc-full}   # private: contains Isaac Sim (Omniverse license forbids public distribution)
TAG=${TAG:-v1}
BASE=persistent_memory:base
SP=/root/miniconda3/envs/behavior6/lib/python3.12/site-packages
SRC_SP=/src/root/miniconda3/envs/behavior6/lib/python3.12/site-packages   # the same folder, as mounted read-only
B=vmp_build
CUR=$BASE

log() { echo "[$(date '+%F %T')] $*"; }

# layer <name>: runs the bash script on stdin in a fresh container of $CUR (sources mounted
# read-only at /src/root and /src/ws, no network), then commits the result as vmp-build:<name>.
layer() {
  local name=$1
  if docker image inspect "vmp-build:$name" >/dev/null 2>&1; then
    cat >/dev/null; CUR="vmp-build:$name"; log "layer $name: exists, skipped"; return
  fi
  log "layer $name: start"
  docker rm -f "$B" >/dev/null 2>&1 || true
  docker run -i --name "$B" --network none -e SP="$SP" -e SRC_SP="$SRC_SP" \
    -v "$PM_ROOT/root_home:/src/root:ro" -v "$PM_ROOT/workspace:/src/ws:ro" \
    "$CUR" bash -euo pipefail -s
  docker commit --change 'CMD ["sleep","infinity"]' "$B" "vmp-build:$name" >/dev/null
  docker rm "$B" >/dev/null
  CUR="vmp-build:$name"
  log "layer $name: done, image now $(docker image inspect "$CUR" --format '{{.Size}}' | awk '{printf "%.1f GB", $1/1e9}')"
}

log "build $REPO:$TAG from $BASE (sources under $PM_ROOT)"
df -h / | tail -1

layer conda_base <<'EOS'
rsync -a --exclude /envs --exclude /pkgs /src/root/miniconda3/ /root/miniconda3/
mkdir -p /root/miniconda3/envs /root/miniconda3/pkgs /root/.local/bin /root/.local/share/uv
rsync -a /src/root/.local/share/uv/python /root/.local/share/uv/
cp -a /src/root/.local/bin/uv /src/root/.local/bin/uvx /src/root/.local/bin/env /src/root/.local/bin/env.fish /root/.local/bin/
EOS

layer env_core <<'EOS'
rsync -a --exclude /lib/python3.12/site-packages/isaacsim --exclude /lib/python3.12/site-packages/nvidia \
  /src/root/miniconda3/envs/behavior6/ /root/miniconda3/envs/behavior6/
EOS

layer env_nvidia <<'EOS'
rsync -a "$SRC_SP/nvidia" "$SP/"
EOS

layer isaacsim_core <<'EOS'
mkdir -p "$SP/isaacsim"
rsync -a --exclude /extscache "$SRC_SP/isaacsim/" "$SP/isaacsim/"
EOS

# Isaac Sim's extension cache is 16 GB: split it into two halves by size (same split both times).
for half in a b; do
layer "isaacsim_ext_$half" <<EOS
cd "\$SRC_SP/isaacsim/extscache"
tot=\$(du -s . | cut -f1)
shopt -s nullglob dotglob
du -s -- * | sort -k2 | awk -v tot="\$tot" '{s+=\$1; print \$2 > (s <= tot/2 ? "/tmp/ext_a" : "/tmp/ext_b")}'
mkdir -p "\$SP/isaacsim/extscache"
rsync -a -r --files-from=/tmp/ext_$half ./ "\$SP/isaacsim/extscache/"
rm -f /tmp/ext_a /tmp/ext_b
EOS
done

layer behavior1k <<'EOS'
mkdir -p /workspace/code
rsync -a --exclude /OmniGibson/appdata/local /src/ws/code/BEHAVIOR-1K/ /workspace/code/BEHAVIOR-1K/
mkdir -p /workspace/code/BEHAVIOR-1K/OmniGibson/appdata/local
EOS

layer openpi <<'EOS'
rsync -a /src/ws/code/openpi/ /workspace/code/openpi/
EOS

layer openpi_comet <<'EOS'
rsync -a /src/ws/code/openpi-comet/ /workspace/code/openpi-comet/
EOS

layer poc <<'EOS'
rsync -a --exclude __pycache__ /src/ws/code/poc/ /workspace/code/poc/
mkdir -p /workspace/data /workspace/checkpoints /workspace/outputs /opt/vla-memory-poc
cat >> /root/.bashrc <<'RC'

# vla-memory-poc: conda (env behavior6 = Isaac Sim 6.0.1 + OmniGibson) and uv-managed Python
. /root/miniconda3/etc/profile.d/conda.sh
export UV_PYTHON_PREFERENCE=only-managed
RC
cat > /opt/vla-memory-poc/IMAGE_INFO <<'INFO'
vla-memory-poc-full image (PRIVATE: contains NVIDIA Isaac Sim, whose Omniverse License Agreement
does not allow public distribution; do not share this image)
Source: https://github.com/SanaJayaKrishna/vla-memory-poc

What is inside
  /root/miniconda3/envs/behavior6   Python 3.12: Isaac Sim 6.0.1 (pip) + OmniGibson/BEHAVIOR-1K (editable)
  /workspace/code/BEHAVIOR-1K       StanfordVL/BEHAVIOR-1K @ b544acbbb76b461349bcba21f93b870b11da6608
  /workspace/code/openpi            wensi-ai/openpi (behavior) @ 0cc8e355f7bac0976db1cc3139b1ff0379feea60
                                    + src/openpi/configs/robots/poc.py (poc/R1Pro, robot name robot_r1)
  /workspace/code/openpi-comet      mli0603/openpi-comet @ 4bb2aa7bb2da32614cac128ebb4b2f96eb66e5b5
  /workspace/code/poc               POC scripts (sim_server, pm_live, pm_memory, policy/CLIP servers, ...)
  openpi and openpi-comet each have their own uv venv (.venv, Python 3.11).

Not inside (mount these at run time)
  /workspace/data          BEHAVIOR-1K assets + task instances (accept the BEHAVIOR license and download
                           them yourself), CLIP ViT-L/14 weights under data/models
  /workspace/checkpoints   pi05_b1k_radio, openpi_comet (pi05-b1kpt50-cs32)
  /workspace/outputs       run outputs
  Do not mount a volume over /workspace itself: that hides the code baked into the image.

Run (needs NVIDIA driver 595.x or newer on the host, tested on RTX PRO 6000 Blackwell)
  docker run -d --name vla-memory-poc --gpus all --network host \
    -v <data>:/workspace/data -v <checkpoints>:/workspace/checkpoints -v <outputs>:/workspace/outputs \
    sanajayakrishna/vla-memory-poc-full:v1
  docker exec -it vla-memory-poc bash      # then: conda activate behavior6
  The first Isaac Sim launch compiles shaders (about 5 minutes); later launches reuse the cache.
INFO
EOS

log "finalize"
BASE_PATH=$(docker image inspect "$BASE" --format '{{range .Config.Env}}{{println .}}{{end}}' | sed -n 's/^PATH=//p')
docker rm -f "$B" >/dev/null 2>&1 || true
docker run --name "$B" --network none "$CUR" bash -c 'rmdir /src/root /src/ws /src'
docker commit \
  --change 'CMD ["sleep","infinity"]' \
  --change 'WORKDIR /workspace' \
  --change "ENV PATH=/root/.local/bin:/root/miniconda3/condabin:$BASE_PATH" \
  --change 'ENV UV_PYTHON_PREFERENCE=only-managed' \
  --change 'LABEL org.opencontainers.image.title="vla-memory-poc-full"org.opencontainers.image.source="https://github.com/SanaJayaKrishna/vla-memory-poc" org.opencontainers.image.description="VLA persistent-memory POC: Isaac Sim 6.0.1 + BEHAVIOR-1K, pi0.5 (openpi) and Comet policy servers, POC scripts. Data and checkpoints not included." behavior1k.commit="b544acbbb76b461349bcba21f93b870b11da6608" openpi.commit="0cc8e355f7bac0976db1cc3139b1ff0379feea60" openpi_comet.commit="4bb2aa7bb2da32614cac128ebb4b2f96eb66e5b5" isaacsim.version="6.0.1"' \
  "$B" vmp-build:final >/dev/null
docker rm "$B" >/dev/null

docker tag vmp-build:final "$REPO:$TAG"
docker tag vmp-build:final "$REPO:latest"
for t in conda_base env_core env_nvidia isaacsim_core isaacsim_ext_a isaacsim_ext_b behavior1k openpi openpi_comet poc final; do
  docker rmi "vmp-build:$t" >/dev/null 2>&1 || true   # untag only; the layers stay in the final image
done
log "built $REPO:$TAG ($(docker image inspect "$REPO:$TAG" --format '{{.Size}}' | awk '{printf "%.1f GB", $1/1e9}'))"
docker history --format '{{.Size}}\t{{.CreatedBy}}' "$REPO:$TAG" | head -14 | cut -c1-110
df -h / | tail -1
echo BUILD_OK
