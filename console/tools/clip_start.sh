#!/bin/bash
# Start (or restart) the CLIP service for the picture memory (M3) inside the container, then wait for /health.
docker exec persistent_memory pkill -f "python -u clip_server.py" 2>/dev/null
sleep 2
docker cp ~/pm_console/container/clip_server.py persistent_memory:/workspace/code/poc/console/clip_server.py
docker exec -d persistent_memory bash -c "cd /workspace/code/poc/console && exec /workspace/code/openpi/.venv/bin/python -u clip_server.py > /workspace/outputs/console/logs/clip_server.log 2>&1"
for i in $(seq 1 40); do
  sleep 3
  if docker exec persistent_memory curl -s -m 3 http://127.0.0.1:8610/health | grep -q '"ok": true'; then echo "CLIP server ready"; exit 0; fi
done
echo "CLIP server did not start; see /workspace/outputs/console/logs/clip_server.log"; exit 1
