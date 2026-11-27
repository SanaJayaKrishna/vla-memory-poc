#!/bin/bash
# Point 3 gate: (re)start the CLIP service (picture memory), then the two gate runs (radio -> poster chain, M5 then M0).
# The sim server is restarted first so it loads the current container code.
cd ~/pm_console
bash tools/clip_start.sh
.venv/bin/python -c "from pm import services; print(services.stop_sim())"
sleep 30
.venv/bin/python tools/batch.py plans/p3_gate.json
echo "pipeline15: all done"
