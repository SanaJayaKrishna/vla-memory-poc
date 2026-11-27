"""Summarise POC batches from the console's run records and traces.

    cd ~/pm_console
    .venv/bin/python tools/analyze.py step3d                 # one table: one row per run, then per command
    .venv/bin/python tools/analyze.py step5 step7 --T 60     # Reach@T with T = 60 s after hand-over
    .venv/bin/python tools/analyze.py step4 --csv out.csv    # also write the per-run rows

Per run (from run.json + its trace summary):
  success, q       the evaluator's result for the loaded task (BDDL goal)
  reach_s          seconds from hand-over until the target first came within 1.5 m of the robot base AND inside the
                   head camera image (Reach); blank = never. Reach@T = reach_s <= T. Computed from trace.jsonl
                   AFTER hand-over only: what the scripted phase (look, turn, tour, navigation) did is not credited.
  min_d, end_d     closest base-to-target distance after hand-over, and the final one (m)
  grasp, lift      the target was grasped / its highest lift above its start height (m)
  path, turn       base path length (m) and total heading change (deg)
  rooms            rooms the base passed through
  memory           memory block, its answer error (m) at hand-over
  ref_s            reach time measured from a common reference instead of hand-over: the end of the turn-away
                   (V2) or the placement in the other room (tour), so the memory's own turning/driving time counts;
                   for other modes the reference is hand-over. Reach@T and the T-curve use ref_s.
  clean            False when the target did not start where it starts in the other runs of the same instance
                   (> 0.15 m away), e.g. an object still held from the previous episode
"""

import argparse
import csv
import json
import statistics as stats
import sys
from collections import defaultdict
from pathlib import Path

APP = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(APP))
from pm import config as C  # noqa: E402

TARGETS = {  # the object each task is about (for Reach and grasp)
    "turning_on_radio": "radio_receiver.n.01_1",
    "hanging_pictures": "poster.n.01_1",
    "make_microwave_popcorn": "popcorn__bag.n.01_1",
    "attach_a_camera_to_a_tripod": "digital_camera.n.01_1",
    "picking_up_trash": "can__of__soda.n.01_1",
}


def load_runs(prefixes):
    runs = []
    for p in sorted((C.CONSOLE_OUT / "runs").glob("*/run.json")):
        try:
            rec = json.loads(p.read_text())
        except (OSError, ValueError):
            continue
        label = rec.get("label", "")
        res = rec.get("result") or {}
        broken = res.get("failure_reason") in ("policy_connection_lost", "policy_error") or not res.get("steps")
        if any(label.startswith(f"{x} · ") for x in prefixes) and rec.get("state") in ("done", "stopped") and not broken:
            runs.append(rec)
    return runs


def after_handover(run_dir, target, hand, reach_m=1.5):
    """(reach_step, min_dist, dist_at_handover) for @target, using only trace rows at or after @hand."""
    path = Path(run_dir) / "trace.jsonl"
    if not path.exists():
        return None, None, None
    reach, dmin, d0 = None, None, None
    for line in path.read_text().splitlines():
        r = json.loads(line)
        if r["step"] < hand or target not in r["obj"]:
            continue
        _, _, _, d, vis = r["obj"][target]
        d0 = d if d0 is None else d0
        dmin = d if dmin is None else min(dmin, d)
        if reach is None and d <= reach_m and vis:
            reach = r["step"]
    return reach, dmin, d0


def row(rec, T):
    res, tr = rec.get("result") or {}, rec.get("trace_summary") or {}
    start = rec.get("start") or {}
    scene = rec.get("task")
    target = (start.get("target") or (rec.get("start_request") or {}).get("target") or TARGETS.get(scene))
    o = (tr.get("objects") or {}).get(target) or {}
    every = tr.get("every_steps") or 10
    hand = start.get("handover_step") or 0
    run_dir = C.CONSOLE_OUT / "runs" / rec.get("run_id", "")
    reach, min_after, d_hand = after_handover(run_dir, target, hand)
    if reach is None and min_after is None:  # no trace file: fall back to the whole-episode summary
        reach, min_after = o.get("reach_step"), o.get("min_dist")
    reach_s = None if reach is None else max(0, reach - hand) / 30.0
    events = {e["event"]: e["step"] for e in start.get("events", [])}
    ref = events.get("turned", events.get("start_room", hand))
    ref_s = None if reach is None else max(0, reach - ref) / 30.0
    first = None
    tpath = run_dir / "trace.jsonl"
    if tpath.exists():
        with open(tpath) as f:
            line = f.readline()
            if line:
                first = json.loads(line)["obj"].get(target, [None, None])[:2]
    q = next((e for e in start.get("events", []) if e["event"] == "memory_query"), {})
    _, key, rep = (rec["label"].split(" · ") + ["", ""])[:3]
    return {
        "key": key,
        "rep": rep,
        "scene": scene,
        "instance": rec.get("instance_id"),
        "mode": start.get("mode", (rec.get("start_request") or {}).get("mode", "default"))
        + ("_moved" if (rec.get("start_request") or {}).get("move_target") else ""),
        "memory": start.get("memory", "M0"),
        "prompt": rec.get("prompt", "")[:60],
        "success": res.get("success"),
        "q": (res.get("q_score") or {}).get("final"),
        "steps": res.get("steps"),
        "handover": hand,
        "target": target,
        "start_d": o.get("start_dist"),
        "start_view": o.get("start_in_view"),
        "hand_d": d_hand,
        "reach_s": None if reach_s is None else round(reach_s, 1),
        "ref_s": None if ref_s is None else round(ref_s, 1),
        f"reach@{T:g}s": ref_s is not None and ref_s <= T,
        "start_xy": first,
        "min_d": min_after,
        "end_d": o.get("end_dist"),
        "grasp": o.get("grasped"),
        "lift": o.get("max_lift_m"),
        "path": tr.get("path_m"),
        "turn": tr.get("turn_deg"),
        "rooms": "→".join(r.removesuffix("_0") for r in tr.get("rooms_visited", [])),
        "end_room": (tr.get("end") or {}).get("room"),
        "mem_err_m": q.get("error_m"),
        "trace": bool(tr),
        "every": every,
        "run_id": rec.get("run_id"),
    }


def mean(xs):
    xs = [x for x in xs if x is not None]
    return round(stats.mean(xs), 2) if xs else None


def rate(xs):
    xs = [bool(x) for x in xs if x is not None]
    return f"{sum(xs)}/{len(xs)}" if xs else "-"


def print_table(rows, cols):
    widths = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    print("  ".join(c.ljust(widths[c]) for c in cols))
    for r in rows:
        print("  ".join(str(r.get(c, "") if r.get(c) is not None else "").ljust(widths[c]) for c in cols))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="+", help="batch names (label prefixes), e.g. step3d step5")
    ap.add_argument("--T", type=float, default=60.0, help="Reach@T window in seconds after hand-over")
    ap.add_argument("--csv", help="also write the per-run rows here")
    ap.add_argument("--group", default=None, help="group by: key (default for step3d), mode+memory (default otherwise)")
    args = ap.parse_args()

    rows = [row(r, args.T) for r in load_runs(args.prefixes)]
    if not rows:
        print("no finished runs with these labels")
        return
    by_inst = defaultdict(list)
    for r in rows:
        if r["start_xy"] and r["start_xy"][0] is not None:
            by_inst[(r["scene"], r["instance"], r["target"])].append(r["start_xy"])
    for r in rows:
        xs = by_inst.get((r["scene"], r["instance"], r["target"]), [])
        if r["start_xy"] and r["start_xy"][0] is not None and len(xs) >= 2:
            mx = stats.median(x for x, _ in xs)
            my = stats.median(y for _, y in xs)
            r["clean"] = ((r["start_xy"][0] - mx) ** 2 + (r["start_xy"][1] - my) ** 2) ** 0.5 <= 0.15
        else:
            r["clean"] = True
    dirty = [r["run_id"] for r in rows if not r["clean"]]
    if dirty:
        print(f"excluded (target did not start in its instance position): {dirty}\n")
    rows = [r for r in rows if r["clean"]]
    rcol = f"reach@{args.T:g}s"
    print(f"## Runs ({len(rows)})")
    print_table(rows, ["key", "rep", "instance", "mode", "memory", "success", "q", "steps", "handover", "start_d",
                       "start_view", "hand_d", "reach_s", "ref_s", rcol, "min_d", "end_d", "grasp", "lift", "path", "turn", "end_room",
                       "mem_err_m"])  # fmt: skip

    group = args.group or ("key" if all(p.startswith("step3") for p in args.prefixes) else "mode+memory")
    if group == "key":
        gkey = lambda r: r["key"]  # noqa: E731
    elif group == "scene":
        gkey = lambda r: r["scene"]  # noqa: E731
    else:
        gkey = lambda r: f"{r['scene']} {r['mode']} {r['memory']}"  # noqa: E731
    groups = defaultdict(list)
    for r in rows:
        groups[gkey(r)].append(r)
    agg = []
    for k, rs in groups.items():
        agg.append({
            "group": k, "n": len(rs), "success": rate(r["success"] for r in rs), rcol: rate(r[rcol] for r in rs),
            "hand_d": mean(r["hand_d"] for r in rs), "reach_s": mean(r["reach_s"] for r in rs),
            "ref_s": mean(r["ref_s"] for r in rs),
            **{f"@{t}s": rate(r["ref_s"] is not None and r["ref_s"] <= t for r in rs) for t in (3, 5, 10, 20, 60)},
            "min_d": mean(r["min_d"] for r in rs),
            "end_d": mean(r["end_d"] for r in rs), "grasp": rate(r["grasp"] for r in rs),
            "lift": mean(r["lift"] for r in rs), "path": mean(r["path"] for r in rs), "turn": mean(r["turn"] for r in rs),
            "end_rooms": ",".join(sorted({str(r["end_room"]).removesuffix("_0") for r in rs})),
            "mem_err_m": mean(r["mem_err_m"] for r in rs),
        })  # fmt: skip
    print(f"\n## Per {group}")
    print_table(agg, ["group", "n", "success", "@3s", "@5s", "@10s", "@20s", "@60s", "hand_d", "reach_s", "ref_s", "min_d", "end_d", "grasp", "lift", "path", "turn",
                      "end_rooms", "mem_err_m"])  # fmt: skip
    if args.csv:
        with open(args.csv, "w", newline="") as f:
            w = csv.DictWriter(f, fieldnames=list(rows[0]))
            w.writeheader()
            w.writerows(rows)
        print(f"\nwrote {args.csv}")


if __name__ == "__main__":
    main()
