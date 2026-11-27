#!/usr/bin/env bash
# Point-2 combined per-run videos: third-person (top) over robot cameras (bottom), 15 fps, <= ~13 MB each.
# Run list: /workspace/outputs/evidence_point2_videos.txt ('<name> <run_id> <steps>' per line, from p2_vlist.py).
# Skips videos already made.
set -euo pipefail
R=/workspace/outputs/console/runs
OUT=/workspace/outputs/evidence_point2/videos; mkdir -p $OUT
while read -r name id steps; do
  [ -z "$name" ] && continue
  [ -s $OUT/$name.mp4 ] && { echo "$name exists"; continue; }
  d=$R/$id/videos
  robot=$(ls $d/*_0.mp4 | head -1)
  kbps=$(( 104000 * 30 / steps ))
  [ $kbps -gt 1400 ] && kbps=1400
  ffmpeg -loglevel error -y -i $d/follow.mp4 -i $robot -filter_complex \
    "[0:v]scale=640:-2,fps=15,setsar=1[a];[1:v]scale=640:-2,fps=15,setsar=1[b];[a][b]vstack=inputs=2[v]" \
    -map "[v]" -c:v libx264 -preset medium -b:v ${kbps}k -maxrate $((kbps * 3 / 2))k -bufsize $((kbps * 2))k \
    -pix_fmt yuv420p -movflags +faststart -an $OUT/$name.mp4 < /dev/null
  echo "$name $(stat -c %s $OUT/$name.mp4) bytes, ${kbps} kbps"
done < /workspace/outputs/evidence_point2_videos.txt
