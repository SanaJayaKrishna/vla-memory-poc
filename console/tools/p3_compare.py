"""Point 3: per-run and per-memory tables for the chain runs (C#1 pass by, C#2 old task, C#3 next task).

    cd ~/pm_console && .venv/bin/python tools/p3_compare.py p3_chain [p3_gate ...] [--json out.json]

Per run (from run.json start events + trace.jsonl, ground truth from the simulator):
  C#1  where the C#3 object was moved (room, distance from every training place, hidden from the C#2 area or not),
       how many look steps it was visible
  C#2  grasp of the C#2 object and why C#2 ended (grasp / time)
  C#3  whether the object was already in view when the command switched (then memory is not needed: flagged),
       the memory's answer (kind, error from the true position, query time), Reach = first time after the switch
       that the object is <= 1.5 m from the robot and inside the head camera image (as in points 1-2), within 60 s
       and by the end (90 s), its time, closest approach, grasp of the C#3 object
Per memory (all valid runs of a chain): reached / runs, median time to reach, grasps, answer errors, memory size.
Runs count as valid only if the episode reached C#3 and C#1 really showed the object (visible_steps > 0).
"""

import argparse
import glob
import json
import math
import statistics
from pathlib import Path

RUNS = "/home/jk/docker/persistent_memory/workspace/outputs/console/runs"
FPS = 30.0


def ev(start, name):
    return [e for e in start.get("events", []) if e["event"] == name]


def load_trace(run_dir):
    p = Path(run_dir) / "trace.jsonl"
    if not p.exists():
        return []
    return [json.loads(line) for line in p.read_text().splitlines() if line.strip()]


def analyse(rec, run_dir):
    st = rec.get("start") or {}
    chain, marks = st.get("chain") or {}, st.get("marks") or {}
    target, c2t = st.get("target"), chain.get("c2_target")
    label = rec.get("label", "")
    key = label.split(" · ")[1] if " · " in label else label
    out = {"run_id": rec["run_id"], "label": label, "key": key, "chain": key.rsplit("_i", 1)[0],
           "instance": rec.get("instance_id"), "memory": st.get("memory"), "state": rec.get("state"),
           "steps": (rec.get("result") or {}).get("steps"), "target": target, "c2_target": c2t}  # fmt: skip
    rel = (ev(st, "relocated") or [{}])[0]
    out.update(moved_room=rel.get("room"), usual_room=rel.get("usual_room"), nearest_training_m=rel.get("nearest_training_m"),
               hidden_from_c2=rel.get("hidden_from_c2"), relocate_failed=bool(ev(st, "relocate_failed")))  # fmt: skip
    looked = (ev(st, "c1_looked") or [{}])[0]
    out["c1_visible_steps"] = looked.get("visible_steps")
    out["c1_s"] = round((marks.get("c2_start", 0) - marks.get("c1_start", 0)) / FPS, 1) if "c2_start" in marks else None
    c2end = (ev(st, "c2_end") or [{}])[0]
    out.update(c2_grasp=("c2_grasp" in marks), c2_end=c2end.get("reason"),
               c2_s=round(c2end.get("steps", 0) / FPS, 1) if c2end else None)  # fmt: skip
    c3s = (ev(st, "c3_start") or [{}])[0]
    q = (ev(st, "memory_query") or [{}])[0]
    out.update(reached_c3=("c3_start" in marks), c3_visible_at_switch=c3s.get("target_visible"),
               c3_dist_at_switch_m=c3s.get("target_dist_m"), answer_kind=(q.get("answer") or {}).get("kind"),
               answer_error_m=q.get("error_m"), answer_object=(q.get("answer") or {}).get("object"),
               query_s=q.get("query_s"))  # fmt: skip
    if "c3_handover" in marks and "c3_start" in marks:
        out["c3_nav_s"] = round((marks["c3_handover"] - marks["c3_start"]) / FPS, 1)
    ms = st.get("memory_stats") or {}
    out["memory_bytes"] = ms.get("bytes")
    out["memory_write_s"] = ms.get("write_s")
    if ms.get("best"):
        out["clip_top"] = ms["best"].get("top", [])[:3]
        out["clip_frames"] = ms["best"].get("frames")
    # C#3 outcome from the trace (every 10 steps)
    rows = load_trace(run_dir)
    t0 = marks.get("c3_start")
    if t0 is not None and rows and target:
        after = [r for r in rows if r["step"] >= t0 and target in r["obj"]]
        reach = next((r["step"] for r in after if r["obj"][target][3] <= 1.5 and r["obj"][target][4]), None)
        out["reach_s"] = None if reach is None else round((reach - t0) / FPS, 1)
        out["reach_60s"] = reach is not None and (reach - t0) <= 60 * FPS
        out["reach_end"] = reach is not None
        out["min_dist_m"] = round(min(r["obj"][target][3] for r in after), 2) if after else None
        out["end_dist_m"] = after[-1]["obj"][target][3] if after else None
        out["grasp_c3"] = any(target in r.get("grasp", {}).values() for r in after)
        out["c3_s"] = round((after[-1]["step"] - t0) / FPS, 1) if after else None
        # also: did the robot pass the C#3 object's usual place first? (habit) - not computed here (needs its old pose)
    out["valid"] = bool(out["reached_c3"] and (out["c1_visible_steps"] or 0) > 0 and not out["relocate_failed"])
    out["memory_needed"] = out["valid"] and not out["c3_visible_at_switch"]
    return out


def table(rows, cols):
    w = {c: max(len(c), *(len(str(r.get(c, ""))) for r in rows)) for c in cols}
    lines = ["  ".join(c.ljust(w[c]) for c in cols)]
    for r in rows:
        lines.append("  ".join(str(r.get(c, "")).ljust(w[c]) for c in cols))
    return "\n".join(lines)


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("prefixes", nargs="+", help="plan names (label prefixes), e.g. p3_chain")
    ap.add_argument("--json", default="")
    args = ap.parse_args()
    runs = []
    for f in sorted(glob.glob(f"{RUNS}/*/run.json")):
        rec = json.load(open(f))
        if not any((rec.get("label") or "").startswith(p + " ") for p in args.prefixes):
            continue
        if (rec.get("start") or {}).get("mode") != "chain" or rec.get("state") != "done":
            continue
        runs.append(analyse(rec, Path(f).parent))
    print(f"{len(runs)} finished chain runs\n")
    print(table(runs, ["key", "instance", "memory", "moved_room", "nearest_training_m", "hidden_from_c2", "c1_visible_steps",
                       "c2_grasp", "c2_end", "c3_visible_at_switch", "answer_kind", "answer_error_m", "c3_nav_s",
                       "reach_s", "min_dist_m", "grasp_c3", "valid"]))  # fmt: skip
    summary = []
    for chain in sorted({r["chain"] for r in runs}):
        for mem in ["M0", "M6", "M3", "M4", "M5"]:
            rs = [r for r in runs if r["chain"] == chain and r["memory"] == mem and r["memory_needed"]]
            if not rs:
                continue
            times = [r["reach_s"] for r in rs if r.get("reach_s") is not None]
            errs = [r["answer_error_m"] for r in rs if r.get("answer_error_m") is not None]
            summary.append({"chain": chain, "memory": mem, "runs": len(rs),
                            "reach_60s": sum(bool(r.get("reach_60s")) for r in rs), "reach_end": sum(bool(r.get("reach_end")) for r in rs),
                            "median_reach_s": round(statistics.median(times), 1) if times else None,
                            "grasp_c3": sum(bool(r.get("grasp_c3")) for r in rs),
                            "median_min_dist_m": round(statistics.median([r["min_dist_m"] for r in rs if r.get("min_dist_m") is not None]), 2),
                            "median_answer_error_m": round(statistics.median(errs), 2) if errs else None,
                            "answered": sum(r.get("answer_kind") is not None for r in rs),
                            "median_memory_bytes": statistics.median([r["memory_bytes"] for r in rs if r.get("memory_bytes")]) if any(r.get("memory_bytes") for r in rs) else None})  # fmt: skip
    print("\nPer memory (valid runs where the C#3 object was out of view at the switch):\n")
    print(table(summary, ["chain", "memory", "runs", "answered", "median_answer_error_m", "reach_60s", "reach_end",
                          "median_reach_s", "median_min_dist_m", "grasp_c3", "median_memory_bytes"]))  # fmt: skip
    excluded = [r for r in runs if not r["memory_needed"]]
    if excluded:
        print("\nNot counted:", ", ".join(f"{r['key']} ({'object in view at the switch' if r['valid'] else 'invalid'})" for r in excluded))
    if args.json:
        Path(args.json).write_text(json.dumps({"runs": runs, "summary": summary}, indent=1))
        print("wrote", args.json)


if __name__ == "__main__":
    main()
