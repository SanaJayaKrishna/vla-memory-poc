"""Build the POC evidence pack: for each claim, the videos of the runs that support it plus keyframe sheets.

Runs inside the container (behavior6 env has cv2 + PyAV):

    python /workspace/code/poc/console/evidence.py /workspace/code/poc/console/evidence.json /workspace/outputs/evidence

Spec (JSON): {"claims": [{"id": "C1_language_ignored", "title": "...", "statement": "...",
                          "runs": [{"label": "step3d · official · r1", "name": "official command"}, ...]}]}
A run is found by its label (newest finished run with that label) or by "run_id".

Output, per claim folder:
  NN_<name>_third-person.mp4   the console's follow camera (15 fps, one frame every 2 steps)
  NN_<name>_robot-cameras.mp4  the evaluator's video (30 fps): wrist cameras left, head camera (what the VLA sees) right
  NN_<name>_sheet.jpg          keyframes of that run: third-person on top, robot cameras below, at start / hand-over /
                               reach / grasp / end, each labelled with simulated time and event
  claim_sheet.jpg              the run sheets of the claim stacked, under the claim's statement
plus index.md and index.csv at the top (claim -> run -> metrics -> files).
Keyframe steps come from run.json (start events, hand-over) and trace.jsonl (reach after hand-over, first grasp).
"""

import csv
import json
import math
import shutil
import sys
import textwrap
import unicodedata
from pathlib import Path

import av
import cv2
import numpy as np

RUNS = Path("/workspace/outputs/console/runs")
TARGETS = {
    "turning_on_radio": "radio_receiver.n.01_1",
    "hanging_pictures": "poster.n.01_1",
    "make_microwave_popcorn": "popcorn__bag.n.01_1",
    "attach_a_camera_to_a_tripod": "digital_camera.n.01_1",
    "picking_up_trash": "can__of__soda.n.01_1",
    "clean_a_trumpet": "scrub_brush.n.01_1",
    "spraying_for_bugs": "insectifuge__atomizer.n.01_1",
}
CELL_W, GAP = 320, 8
FONT = cv2.FONT_HERSHEY_SIMPLEX


def ascii_(s):
    s = str(s).replace("π", "pi").replace("·", "-").replace("→", "->").replace("’", "'")
    return unicodedata.normalize("NFKD", s).encode("ascii", "ignore").decode()


def find_run(sel):
    if sel.get("run_id"):
        return json.loads((RUNS / sel["run_id"] / "run.json").read_text())
    best = None
    for p in RUNS.glob("*/run.json"):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        res = rec.get("result") or {}
        if rec.get("label") == sel["label"] and rec.get("state") == "done" and res.get("steps"):
            if best is None or rec.get("started", "") > best.get("started", ""):
                best = rec
    if best is None:
        raise SystemExit(f"no finished run labelled {sel['label']!r}")
    return best


def trace_rows(run_dir):
    p = run_dir / "trace.jsonl"
    return [json.loads(x) for x in p.read_text().splitlines()] if p.exists() else []


def usual_place(rec, target):
    """Mean of the target's 300 training placements (placements.json next to this file), or None."""
    p = Path(__file__).with_name("placements.json")
    try:
        return json.loads(p.read_text())[rec.get("task")][target]["mean"]
    except (OSError, ValueError, KeyError):
        return None


def chain_keyframes(rec, rows, start, target, steps):
    """Point 3 chain: C#1 sighting, C#2 start, C#3 command switch, hand-over after the memory's drive, reach, end."""
    marks = start.get("marks") or {}
    obj = target.split(".")[0].split("_")[0]  # short name for a 320 px cell: poster, radio
    c1, c2, c3, h3 = (marks.get(k) for k in ("c1_start", "c2_start", "c3_start", "c3_handover"))
    out = []
    seen = [r["step"] for r in rows if c2 is not None and r["step"] < c2 and target in r["obj"] and r["obj"][target][4]]
    looked = next((e for e in start.get("events", []) if e["event"] == "c1_looked"), {})
    if seen:  # in the image by projection; the look's ray check says whether it was really visible
        hidden = looked.get("visible_steps") == 0
        out.append((seen[len(seen) // 2], f"C#1 looks, {obj} hidden" if hidden else f"C#1 sees the {obj}"))
    if c2 is not None:
        out.append((c2, "C#2 VLA, old task"))
    reach = grasp = None
    if c3 is not None:
        out.append((c3, f"C#3 switch to {obj}"))
        if h3 is not None and h3 - c3 >= 15:
            out.append((h3, "C#3 VLA takes over"))
        reach = next((r["step"] for r in rows if r["step"] >= c3 and target in r["obj"]
                      and r["obj"][target][3] <= 1.5 and r["obj"][target][4]), None)  # fmt: skip
        grasp = next((r["step"] for r in rows if r["step"] >= c3 and target in r["grasp"].values()), None)
        if reach is not None:
            out.append((reach, f"C#3 reached {obj}"))
        if grasp is not None and (reach is None or grasp - reach >= 15):
            out.append((grasp, f"C#3 grasps {obj}"))
    if not out or steps - 1 - out[-1][0] >= 15:
        out.append((max(0, steps - 1), "end"))
    out.sort()
    while len(out) > 6:
        out.pop(-2)
    return out, {"reach": reach, "grasp": grasp, "hand": c3 or 0, "target": target}


def keyframes(rec, rows):
    """[(step, label)] at most 6, in time order."""
    start = rec.get("start") or {}
    target = start.get("target") or TARGETS.get(rec.get("task"))
    if start.get("mode") == "chain":
        steps = (rec.get("result") or {}).get("steps") or (rows[-1]["step"] if rows else 0)
        return chain_keyframes(rec, rows, start, target, steps)
    hand = start.get("handover_step") or 0
    events = {e["event"]: e["step"] for e in start.get("events", [])}
    steps = (rec.get("result") or {}).get("steps") or (rows[-1]["step"] if rows else 0)
    reach = next((r["step"] for r in rows if r["step"] >= hand and target in r["obj"]
                  and r["obj"][target][3] <= 1.5 and r["obj"][target][4]), None)  # fmt: skip
    grasp = next((r["step"] for r in rows if r["grasp"]), None)
    cand = [(0, "start", 0)]
    if "start_room" in events:
        cand.append((events["start_room"], "placed in start room", 3))
    elif "turned" in events and events["turned"] != hand:
        cand.append((events["turned"], "turned away, radio moved" if "moved_target" in events else "turned away", 3))
    seen = [r["step"] for r in rows if r["step"] < hand and target in r["obj"] and r["obj"][target][4]]
    if seen and start.get("mode") == "look_away":  # the middle of what the robot saw before turning away
        cand.append((seen[len(seen) // 2], "sees target (moved here)" if "relocated" in events else "sees target", 2))
    near_usual = None
    usual = usual_place(rec, target) if "relocated" in events else None
    if usual:  # only when the robot was not already there at hand-over (else trivially true)
        d = [(r["step"], math.hypot(r["x"] - usual[0], r["y"] - usual[1])) for r in rows if r["step"] >= hand]
        if d and d[0][1] > 1.5:
            near_usual = next((s for s, x in d if x <= 1.5), None)
            if near_usual is not None:
                cand.append((near_usual, "at target's usual place", 1))
    if hand:
        cand.append((hand, "hand-over to VLA", 2))
    if reach is not None:
        cand.append((reach, "reached target", 1))
    if grasp is not None:
        cand.append((grasp, "grasp", 1))
    cand.append((max(0, steps - 1), "end", 0))
    cand.sort()
    out = []
    for s, lab, pri in cand:
        if out and s - out[-1][0] < 15:
            if pri < out[-1][2]:
                out[-1] = (s, lab, pri)
            continue
        out.append((s, lab, pri))
    while len(out) > 6:
        i = max(range(len(out)), key=lambda k: (out[k][2], -k))
        out.pop(i)
    return [(s, lab) for s, lab, _ in out], {"reach": reach, "grasp": grasp, "hand": hand, "target": target}


def grab(path, idxs):
    """{index: BGR frame} for the wanted frame indices (clamped to the video's length)."""
    if not path.exists():
        return {}
    want, got, last = sorted(set(idxs)), {}, None
    with av.open(str(path)) as c:
        for i, fr in enumerate(c.decode(video=0)):
            last = fr
            if i in want:
                got[i] = cv2.cvtColor(fr.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
            if len(got) == len(want):
                break
    if last is not None:
        img = cv2.cvtColor(last.to_ndarray(format="rgb24"), cv2.COLOR_RGB2BGR)
        for i in want:
            got.setdefault(i, img)
    return got


def wrap_px(text, width, scale, thick):
    """Greedy word wrap so that every line, drawn with put(), fits in `width` pixels."""
    lines, cur = [], ""
    for word in ascii_(text).split():
        trial = f"{cur} {word}".strip()
        if cur and cv2.getTextSize(trial, FONT, scale, thick)[0][0] > width:
            lines.append(cur)
            cur = word
        else:
            cur = trial
    return lines + ([cur] if cur else [])


def put(img, text, org, scale=0.5, color=(30, 30, 30), thick=1):
    cv2.putText(img, ascii_(text), org, FONT, scale, color, thick, cv2.LINE_AA)


def run_sheet(rec, title):
    run_dir = RUNS / rec["run_id"]
    rows = trace_rows(run_dir)
    kf, info = keyframes(rec, rows)
    vids = sorted((run_dir / "videos").glob("*.mp4"))
    follow = run_dir / "videos" / "follow.mp4"
    robot = next((v for v in vids if v.name != "follow.mp4"), Path("/nonexistent"))
    # the renderer lags 1-2 frames behind a teleport, and the follow camera is aimed one capture ahead:
    # the "start" keyframe uses the 3rd third-person frame and the 4th robot-camera frame
    fi = {s: (2 if s == 0 else s // 2) for s, _ in kf}
    ri = {s: (3 if s == 0 else s) for s, _ in kf}
    f_frames = grab(follow, list(fi.values()))
    r_frames = grab(robot, list(ri.values()))
    fh, rh, cap = int(CELL_W * 540 / 960), int(CELL_W * 448 / 672), 24
    ev = {e["event"]: e for e in (rec.get("start") or {}).get("events", [])}
    rel = ev.get("relocated")
    mode = (rec.get("start") or {}).get("mode")
    when = "the look" if mode == "look_away" else "C#1" if mode == "chain" else "the start"
    if rel and mode == "chain":
        moved = (f"C#3 object moved {rel['moved_m']} m before C#1, to free floor in {rel.get('room')} "
                 f"{rel['nearest_training_m']} m from every training placement, "
                 f"{'out of sight of' if rel.get('hidden_from_c2') else 'in floor view of'} the C#2 area")  # fmt: skip
    else:
        moved = (f"target moved {rel['moved_m']} m before {when}, to free floor {rel['nearest_training_m']} m from every "
                 f"training placement, {rel.get('robot_dist_m')} m from the robot" if rel else
                 "target relocation FAILED: target at its instance place" if "relocate_failed" in ev else None)  # fmt: skip
    head = 104 if moved else 86
    W = len(kf) * CELL_W + (len(kf) + 1) * GAP
    H = head + cap + fh + GAP + rh + GAP
    sheet = np.full((H, W, 3), 255, np.uint8)
    res, start = rec.get("result") or {}, rec.get("start") or {}
    reach_s = None if info["reach"] is None else (info["reach"] - info["hand"]) / 30
    put(sheet, f"{title}   [{rec['run_id']}]", (GAP, 20), 0.55, (0, 0, 0), 1)
    # policy_server is set per run (the server that answered); policy_label is the sim server's start-up label,
    # stale when the policy server was switched without restarting the sim server
    pol = rec.get("policy_server") or rec.get("policy_label", "")
    pol = "Comet pt50 (50 tasks)" if "Comet" in pol else "radio checkpoint" if "radio" in pol else pol[:40]
    put(sheet, f"task {rec.get('task')}, instance {rec.get('instance_id')}, policy: pi0.5 {pol}", (GAP, 40))
    if mode == "chain":
        ch = start.get("chain") or {}
        cut = lambda t, n: t if len(t) <= n else t[:n].rsplit(" ", 1)[0] + " ..."
        put(sheet, f"C#2: {cut(rec.get('prompt', ''), 62)} | C#3: {cut(ch.get('c3_prompt', ''), 72)}", (GAP, 58))
        q = ev.get("memory_query") or {}
        ans = q.get("answer") or {}
        put(sheet, (f"memory {start.get('memory', 'M0')}: answer {ans.get('kind', 'none')}"
                    f"{'' if q.get('error_m') is None else f' ({q['error_m']:.1f} m from the object)'} | C#2 grasp "
                    f"{'yes' if 'c2_grasp' in (start.get('marks') or {}) else 'no'} | C#3 reach after the switch "
                    f"{'never' if reach_s is None else f'{reach_s:.1f} s'} | C#3 grasp {'yes' if info['grasp'] is not None else 'no'}"),
            (GAP, 76))  # fmt: skip
    else:
        put(sheet, f"command: {rec.get('prompt', '')[:120]}", (GAP, 58))
        put(sheet, (f"start {start.get('mode', 'default')} / memory {start.get('memory', 'M0')} | success {res.get('success')} "
                    f"q {(res.get('q_score') or {}).get('final')} | reach after hand-over "
                    f"{'never' if reach_s is None else f'{reach_s:.1f} s'} | grasp {'yes' if info['grasp'] is not None else 'no'} "
                    f"| {res.get('steps')} steps"), (GAP, 76))  # fmt: skip
    if moved:
        put(sheet, moved, (GAP, 94), 0.5, (0, 0, 160))
    for k, (s, lab) in enumerate(kf):
        x = GAP + k * (CELL_W + GAP)
        put(sheet, f"t={s / 30:.1f}s  {lab}", (x, head + 16), 0.5, (150, 60, 0) if "reach" in lab or "grasp" in lab else (30, 30, 30))
        f = f_frames.get(fi[s])
        if f is not None:
            sheet[head + cap:head + cap + fh, x:x + CELL_W] = cv2.resize(f, (CELL_W, fh), interpolation=cv2.INTER_AREA)
        r = r_frames.get(ri[s])
        if r is not None:
            y = head + cap + fh + GAP
            sheet[y:y + rh, x:x + CELL_W] = cv2.resize(r, (CELL_W, rh), interpolation=cv2.INTER_AREA)
    return sheet, kf, info, reach_s, follow, robot


def main():
    spec = json.loads(Path(sys.argv[1]).read_text())
    out = Path(sys.argv[2])
    out.mkdir(parents=True, exist_ok=True)
    index_rows, md = [], ["# POC evidence pack", "",
                          "Each folder backs one claim: the runs' videos and keyframe sheets (third-person on top, robot cameras "
                          "below: wrist cameras left, head camera right = what the VLA sees). Times are simulated seconds "
                          "(30 steps = 1 s). Reach = target within 1.5 m of the robot base and inside the head-camera image, "
                          "counted after hand-over.", ""]  # fmt: skip
    for claim in spec["claims"]:
        cdir = out / claim["id"]
        if cdir.exists():
            shutil.rmtree(cdir)
        cdir.mkdir(parents=True)
        md += [f"## {claim['id']}: {claim['title']}", "", claim["statement"], "",
               "| # | Run | Run id | Instance | Start / memory | Success | q | Reach after hand-over | Grasp | Files |",
               "| --- | --- | --- | --- | --- | --- | --- | --- | --- | --- |"]  # fmt: skip
        sheets = []
        for n, sel in enumerate(claim["runs"], 1):
            rec = find_run(sel)
            name = sel.get("name") or sel.get("label")
            slug = "".join(ch if ch.isalnum() else "_" for ch in ascii_(name).lower()).strip("_")[:40]
            sheet, kf, info, reach_s, follow, robot = run_sheet(rec, f"{n}. {name}")
            sheet_name = f"{n:02d}_{slug}_sheet.jpg"
            cv2.imwrite(str(cdir / sheet_name), sheet, [cv2.IMWRITE_JPEG_QUALITY, 88])
            files = [sheet_name]
            for src, tag in ((follow, "third-person"), (robot, "robot-cameras")):
                if src.exists():
                    dst = f"{n:02d}_{slug}_{tag}.mp4"
                    shutil.copy2(src, cdir / dst)
                    files.append(dst)
            sheets.append(sheet)
            res, start = rec.get("result") or {}, rec.get("start") or {}
            row = {
                "claim": claim["id"], "n": n, "name": name, "run_id": rec["run_id"], "label": rec.get("label", ""),
                "task": rec.get("task"), "instance": rec.get("instance_id"), "command": rec.get("prompt", ""),
                "start": start.get("mode", "default"), "memory": start.get("memory", "M0"),
                "success": res.get("success"), "q": (res.get("q_score") or {}).get("final"), "steps": res.get("steps"),
                "reach_after_handover_s": None if reach_s is None else round(reach_s, 1),
                "grasp": info["grasp"] is not None, "keyframes": "; ".join(f"{s / 30:.1f}s {lab}" for s, lab in kf),
                "files": " ".join(files),
            }  # fmt: skip
            index_rows.append(row)
            md.append(f"| {n} | {name} | `{rec['run_id']}` | {row['instance']} | {row['start']} / {row['memory']} | "
                      f"{row['success']} | {row['q']} | {'never' if reach_s is None else f'{reach_s:.1f} s'} | "
                      f"{'yes' if row['grasp'] else 'no'} | {', '.join(files)} |")  # fmt: skip
            print(f"{claim['id']} #{n} {name}: {rec['run_id']} keyframes {kf}", flush=True)
        # claim sheet: statement on top, run sheets stacked
        W = max(s.shape[1] for s in sheets)
        # title (bold) and statement, each wrapped to the sheet width as measured in pixels
        lines = [(ln, 0.6, 2) for ln in wrap_px(f"{claim['id']}: {claim['title']}.", W - 2 * GAP, 0.6, 2)]
        lines += [(ln, 0.55, 1) for ln in wrap_px(claim["statement"], W - 2 * GAP, 0.55, 1)]
        top = np.full((22 * len(lines) + 16, W, 3), 245, np.uint8)
        for i, (line, scale, thick) in enumerate(lines):
            put(top, line, (GAP, 22 + 22 * i), scale, (0, 0, 0), thick)
        padded = [np.pad(s, ((0, 12), (0, W - s.shape[1]), (0, 0)), constant_values=255) for s in sheets]
        cv2.imwrite(str(cdir / "claim_sheet.jpg"), np.vstack([top] + padded), [cv2.IMWRITE_JPEG_QUALITY, 85])
        md += ["", "Claim sheet: `claim_sheet.jpg`.", ""]
    (out / "index.md").write_text("\n".join(md) + "\n")
    with open(out / "index.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=list(index_rows[0]))
        w.writeheader()
        w.writerows(index_rows)
    print(f"wrote {out} ({len(index_rows)} runs, {len(spec['claims'])} claims)")


if __name__ == "__main__":
    main()
