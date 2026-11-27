import glob, json, os
R = "/home/jk/docker/persistent_memory/workspace/outputs/console/runs"
for d in sorted(glob.glob(R + "/*")):
    try: run = json.load(open(d + "/run.json"))
    except Exception: continue
    lab = run.get("label") or ""
    if not lab.startswith("p2_moved"): continue
    st = run.get("start") or {}
    tgt = st.get("target")
    evs = st.get("events", [])
    print(lab, os.path.basename(d), "target", tgt, "state", run.get("state"))
    for e in evs:
        if e["event"] in ("relocated", "relocate_failed", "face_with", "turned", "handover", "look_done"):
            print("   ", {k: v for k, v in e.items() if k not in ("candidates_xy",)})
    rows = [json.loads(l) for l in open(d + "/trace.jsonl")]
    look = [(r["step"], r["obj"].get(tgt, [0]*5)[4], round(r["obj"].get(tgt, [0]*5)[3], 2)) for r in rows if r["step"] <= 170]
    print("    look-phase (step, in_view, dist):", look)
