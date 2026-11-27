"""Point 2 vs point 1, run by run (same task, same instance, same target object, same policy).

Four conditions: p1_inview (objects in view), p2_outview (seen, then out of view, object in its usual place),
p2_moved (seen, then out of view, object moved >= 2 m from every training placement) and p2_moved_inview (the
control: moved as in p2_moved, but in view at hand-over). Habit measure: did the robot
come within 1.5 m of the target's usual place (mean of its 300 training placements) after hand-over, and when?

Reads run.json + trace.jsonl of the p1_inview and p2_outview runs on gpu-host and prints one row per task/instance:
whether the objects were out of view at hand-over (point 2), seconds from hand-over until the target is first back
in the head camera and until it is reached (<= 1.5 m and in the head camera image, the console's Reach rule),
whether it was picked up, task success and goal score. Writes the rows to /tmp/p2_compare.json as well.

    python3 p2_compare.py
"""

import glob
import json
import os

R = "/home/jk/docker/persistent_memory/workspace/outputs/console/runs"
PLACES = json.load(open("/home/jk/pm_console/container/placements.json"))
FPS = 30
REACH_M = 1.5


def load(prefix):
    out = {}
    for d in sorted(glob.glob(R + "/*")):
        try:
            run = json.load(open(d + "/run.json"))
        except Exception:
            continue
        lab = run.get("label") or ""
        if not lab.startswith(prefix + " · ") or run.get("state") != "done":
            continue
        key = lab.split(" · ")[1]  # e.g. radio_i0
        out[key] = (d, run)  # later runs overwrite earlier ones
    return out


def row(d, run):
    st = run.get("start") or {}
    target = (st.get("target") or (run.get("start_request") or {}).get("target"))
    hand = int(st.get("handover_step") or 0)
    ev = {e["event"]: e for e in st.get("events", [])}
    rows = [json.loads(line) for line in open(d + "/trace.jsonl")] if os.path.exists(d + "/trace.jsonl") else []
    after = [r for r in rows if r["step"] >= hand]
    r0 = after[0] if after else None
    in_view_at_hand = {k: bool(v[4]) for k, v in (r0 or {}).get("obj", {}).items()}
    see = next((r["step"] for r in after if r["obj"].get(target, [0] * 5)[4]), None)
    reach = next((r["step"] for r in after if r["obj"].get(target, [0] * 5)[4] and r["obj"][target][3] <= REACH_M), None)
    objs = (run.get("trace_summary") or {}).get("objects") or {}
    tobj = objs.get(target, {})
    usual = PLACES.get(run.get("task") or "", {}).get(target, {}).get("mean")
    near_usual, d_usual = None, []
    if usual:
        d_usual = [((r["x"] - usual[0]) ** 2 + (r["y"] - usual[1]) ** 2) ** 0.5 for r in after]
        near_usual = next((r["step"] for r, d in zip(after, d_usual) if d <= REACH_M), None)
    d_tgt = [r["obj"][target][3] for r in after if target in r["obj"]]
    look = [r["step"] for r in rows if r["step"] < hand and r["obj"].get(target, [0] * 5)[4]]
    rel = ev.get("relocated") or ev.get("relocate_failed")
    res = run.get("result") or {}
    return {
        "run_id": os.path.basename(d),
        "instance_id": run.get("instance_id"),
        "target": target,
        "handover_step": hand,
        "handover_s": round(hand / FPS, 1),
        "turned_err_deg": (ev.get("turned") or {}).get("err_deg"),
        "face_with_fits": (ev.get("face_with") or {}).get("fits"),
        "target_in_view_at_handover": in_view_at_hand.get(target),
        "any_object_in_view_at_handover": any(in_view_at_hand.values()) if in_view_at_hand else None,
        "objects_in_view_at_handover": sorted(k for k, v in in_view_at_hand.items() if v),
        "dist_at_handover_m": round(r0["obj"][target][3], 2) if r0 and target in r0["obj"] else None,
        "see_again_s": None if see is None else round((see - hand) / FPS, 1),
        "reach_s": None if reach is None else round((reach - hand) / FPS, 1),
        "relocated": rel,
        "usual_place_xy": usual[:2] if usual else None,
        "went_to_usual_place_s": None if near_usual is None else round((near_usual - hand) / FPS, 1),
        "seen_during_look_s": round(len(look) * 10 / FPS, 1),  # trace rows are 10 steps apart
        "usual_at_handover_m": round(d_usual[0], 2) if d_usual else None,
        "usual_closest_after_m": round(min(d_usual), 2) if d_usual else None,
        "usual_at_end_m": round(d_usual[-1], 2) if d_usual else None,
        "target_closest_after_m": round(min(d_tgt), 2) if d_tgt else None,
        "target_at_end_m": round(d_tgt[-1], 2) if d_tgt else None,
        "picked_up": bool(tobj.get("grasped")),
        "lift_m": tobj.get("max_lift_m"),
        "success": bool(res.get("success")),
        "q": (res.get("q_score") or {}).get("final"),
        "steps": res.get("steps"),
        "path_m": (run.get("trace_summary") or {}).get("path_m"),
    }


def main():
    plans = {"p1": load("p1_inview"), "p2": load("p2_outview"), "p2m": load("p2_moved"), "p2mi": load("p2_moved_inview")}
    table = []
    for key in sorted(set().union(*plans.values())):
        table.append({"key": key, **{k: (row(*v[key]) if key in v else None) for k, v in plans.items()}})

    def fmt(x):
        if not x:
            return "-"
        return (f"see {x['see_again_s']}s reach {x['reach_s']}s pick {'Y' if x['picked_up'] else 'n'} "
                f"succ {'Y' if x['success'] else 'n'} q {x['q']}")

    for t in table:
        print(f"{t['key']:12s} P1 [{fmt(t['p1'])}]")
        for k in ("p2", "p2m", "p2mi"):
            b = t[k] or {}
            if not b:
                continue
            rel = b.get("relocated") or {}
            print(f"{'':12s} {k.upper():4s}[{fmt(b)}] hand@{b.get('handover_s')}s target_in_view_at_hand "
                  f"{b.get('target_in_view_at_handover')} others {b.get('objects_in_view_at_handover')} d {b.get('dist_at_handover_m')} m "
                  f"usual-place {b.get('went_to_usual_place_s')}s path {b.get('path_m')}\n{'':16s}seen-in-look {b.get('seen_during_look_s')}s "
                  f"usual: hand {b.get('usual_at_handover_m')} closest {b.get('usual_closest_after_m')} end {b.get('usual_at_end_m')} | "
                  f"target: hand {b.get('dist_at_handover_m')} closest {b.get('target_closest_after_m')} end {b.get('target_at_end_m')}"
                  + (f" moved {rel.get('moved_m')} m, {rel.get('nearest_training_m')} m from training" if rel else ""))
    json.dump(table, open("/tmp/p2_compare.json", "w"), indent=1)


if __name__ == "__main__":
    main()
