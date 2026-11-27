#!/bin/bash
# Point 3 main runs (plan p3_main): 2 chains x instances 301-303 x memory M3/M4/M6/M0/M5. CLIP service needed for M3.
# The sim server is restarted first so it loads the current container code (clean-scene restore per run).
cd ~/pm_console
bash tools/clip_start.sh || exit 1
.venv/bin/python -c "from pm import services; print(services.stop_sim())"
sleep 40
.venv/bin/python tools/batch.py plans/p3_main.json
.venv/bin/python tools/p3_compare.py p3_main --json logs/p3_compare.json > logs/p3_compare.txt 2>&1
echo "pipeline16: all done"
