#!/usr/bin/env bash
# Push the full image to its PRIVATE Docker Hub repo once build + tests have passed.
# Waits for the vmp-build tmux session; refuses to push if the repo is publicly visible.
set -uo pipefail
cd "$(dirname "$0")"
REPO=${REPO:-sanajayakrishna/vla-memory-poc-full}
log() { echo "[$(date '+%F %T')] $*"; }

while tmux has-session -t vmp-build 2>/dev/null; do sleep 30; done
last=$(tail -1 build.log)
if [ "$last" != "PIPELINE build=0 test=0" ]; then log "not pushing: $last"; echo PUSH_SKIPPED; exit 1; fi

code=$(curl -s -o /dev/null -w "%{http_code}" "https://hub.docker.com/v2/repositories/$REPO/")
if [ "$code" != "404" ]; then log "not pushing: $REPO is publicly visible (HTTP $code)"; echo PUSH_SKIPPED; exit 1; fi

log "pushing $REPO:v1 ($(docker image inspect "$REPO:v1" --format '{{.Size}}' | awk '{printf "%.1f GB uncompressed", $1/1e9}'))"
ok=0
for attempt in 1 2 3 4 5; do
  if docker push "$REPO:v1"; then ok=1; break; fi
  log "push attempt $attempt failed; retrying in 120 s (finished layers are not re-sent)"; sleep 120
done
[ $ok = 1 ] || { log "push failed after 5 attempts"; echo PUSH_FAILED; exit 1; }
docker push "$REPO:latest" || { echo PUSH_FAILED; exit 1; }

log "registry now has:"; docker buildx imagetools inspect "$REPO:v1" | head -6
code=$(curl -s -o /dev/null -w "%{http_code}" "https://hub.docker.com/v2/repositories/$REPO/")
log "public visibility check after push: HTTP $code (404 = still private)"
echo PUSH_OK
