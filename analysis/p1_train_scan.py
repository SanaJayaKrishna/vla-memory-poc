import glob
import json

R = "/home/jk/docker/persistent_memory/workspace/outputs/console/runs"
for p in sorted(glob.glob(R + "/*/run.json")):
    rec = json.load(open(p))
    if not rec.get("label", "").startswith("p1_train"):
        continue
    ts, res = rec.get("trace_summary") or {}, rec.get("result") or {}
    parts = []
    for o, v in ts.get("objects", {}).items():
        rs = v.get("reach_step")
        reach = f"{rs / 30:.1f}s" if rs is not None else "-"
        parts.append(f"{o.split('.')[0]}: in-view-at-start {v.get('start_in_view')}, reach {reach}, "
                     f"grasp {'Y' if v.get('grasped') else 'n'}, lift {v.get('max_lift_m')}")
    print(rec["label"].split(" · ")[1], "inst", rec.get("instance_id"), "q", (res.get("q_score") or {}).get("final"))
    for x in parts:
        print("    " + x)
