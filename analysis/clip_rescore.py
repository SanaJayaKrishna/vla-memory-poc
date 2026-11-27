"""Offline re-scoring of a picture-memory (M3) run with CLIP: where do the frames that show the object rank?

Point 3 used this to explain why M3 failed. For run 20261119_165512_turning_on_radio_301 (radio -> poster,
instance 301) the C#1 frames with the poster in view ranked 126-156 of 159 for "a photo of a poster"; the top
frame was a C#2 frame of the red radio in the gripper. The commands were first run inline on 19 Nov 2026;
this script is the same procedure as a file.

Procedure (same as the M3 memory block's scoring rule, fixed before the runs):
  1. take every 10th frame of the evaluator's robot-camera video up to --max-step (one video frame per step),
     cropped to the head camera (the right 448x448 of the 672x448 video);
  2. embed each frame with the CLIP service (six crops per frame: full, centre, four quarters);
  3. score = similarity to the query text minus the mean similarity to four neutral texts, best crop per frame;
  4. rank all frames and report where the frames of the C#1 look (--c1 FIRST LAST, in steps) land.

Run inside the container with the openpi venv, while the CLIP service runs (console/tools/clip_start.sh):
    /workspace/code/openpi/.venv/bin/python clip_rescore.py \
        /workspace/outputs/console/runs/20261119_165512_turning_on_radio_301 --text "a photo of a poster" --c1 50 140
Add --figure out.jpg to save the best C#1 frame next to the overall top frame (needs Pillow).
"""

import argparse
import base64
import glob
import json
import os
import subprocess
import tempfile
import urllib.request

import numpy as np

NEUTRAL = ["a photo of a room", "a photo of a wall", "a photo of a floor", "a photo of furniture"]


def post(url, path, data, ctype):
    req = urllib.request.Request(url + path, data=data, headers={"Content-Type": ctype})
    o = json.loads(urllib.request.urlopen(req, timeout=60).read())
    return np.frombuffer(base64.b64decode(o["emb"]), dtype=np.float16).reshape(o["k"], o["d"]).astype(np.float32)


def main():
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("run_dir", help="a run folder under /workspace/outputs/console/runs")
    ap.add_argument("--text", default="a photo of a poster", help="the memory query")
    ap.add_argument("--c1", nargs=2, type=int, default=(50, 140), metavar=("FIRST", "LAST"),
                    help="steps of the C#1 look whose ranks are reported")
    ap.add_argument("--every", type=int, default=10, help="take every Nth frame (the memory wrote every 10 steps)")
    ap.add_argument("--max-step", type=int, default=1580, help="last step to score")
    ap.add_argument("--url", default=os.environ.get("PM_CLIP_URL", "http://127.0.0.1:8610"), help="CLIP service")
    ap.add_argument("--figure", help="save the best C#1 frame next to the top frame to this .jpg")
    a = ap.parse_args()

    videos = [v for v in glob.glob(os.path.join(a.run_dir, "videos", "*.mp4")) if not v.endswith("follow.mp4")]
    if not videos:
        raise SystemExit(f"no robot-camera video in {a.run_dir}/videos")
    work = tempfile.mkdtemp(prefix="clip_rescore_")
    vf = f"select=not(mod(n\\,{a.every}))*lte(n\\,{a.max_step}),crop=448:448:224:0"
    subprocess.run(["ffmpeg", "-loglevel", "error", "-i", videos[0], "-vf", vf, "-vsync", "0", "-q:v", "3",
                    os.path.join(work, "f_%04d.jpg")], check=True)
    files = sorted(glob.glob(os.path.join(work, "f_*.jpg")))

    t = post(a.url, "/text", json.dumps({"texts": [a.text] + NEUTRAL}).encode(), "application/json")
    rows = []  # (step, score, best crop, raw similarity, file)
    for i, f in enumerate(files):
        e = post(a.url, "/image", open(f, "rb").read(), "image/jpeg")
        s = e @ t.T
        sc = s[:, 0] - s[:, 1:].mean(1)
        rows.append((i * a.every, float(sc.max()), int(sc.argmax()), float(s[:, 0].max()), f))
    order = sorted(rows, key=lambda r: -r[1])
    rank = {r[0]: k + 1 for k, r in enumerate(order)}
    c1 = [r for r in rows if a.c1[0] <= r[0] <= a.c1[1]]

    print(f"frames scored: {len(rows)} (every {a.every} steps up to step {a.max_step}); query {a.text!r}")
    print("top 5 (step, score, crop):", [(r[0], round(r[1], 4), r[2]) for r in order[:5]])
    print(f"C#1 frames, steps {a.c1[0]}-{a.c1[1]} (step, score, crop, rank):",
          [(r[0], round(r[1], 4), r[2], rank[r[0]]) for r in c1])
    if c1:
        print(f"C#1 ranks: best {min(rank[r[0]] for r in c1)}, worst {max(rank[r[0]] for r in c1)} of {len(rows)}")

    if a.figure and c1:
        from PIL import Image, ImageDraw

        best_c1 = min(c1, key=lambda r: rank[r[0]])
        top = order[0]
        im_a, im_b = Image.open(best_c1[4]), Image.open(top[4])
        out = Image.new("RGB", (im_a.width + im_b.width + 10, im_a.height + 30), "white")
        out.paste(im_a, (0, 30))
        out.paste(im_b, (im_a.width + 10, 30))
        d = ImageDraw.Draw(out)
        d.text((5, 8), f"C#1 step {best_c1[0]}: rank {rank[best_c1[0]]}/{len(rows)}", fill="black")
        d.text((im_a.width + 15, 8), f"step {top[0]}: best match (rank 1)", fill="black")
        out.save(a.figure)
        print("figure saved:", a.figure)


if __name__ == "__main__":
    main()
