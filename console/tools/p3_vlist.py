"""Write the run list for p3_videos.sh: '<chain>_<instance>_<memory> <run_id> <steps>' per line."""
import json
BASE = "/home/jk/docker/persistent_memory/workspace/outputs"
spec = json.load(open(f"{BASE}/evidence_point3.json"))
out = []
for c in spec["claims"]:
    chain = "radio_poster" if "radio_poster" in c["id"] else "poster_radio"
    inst = c["id"].rsplit("_", 1)[1]
    for r in c["runs"]:
        rec = json.load(open(f"{BASE}/console/runs/{r['run_id']}/run.json"))
        mem = r["name"].split()[0]
        out.append(f"{chain}_{inst}_{mem} {r['run_id']} {rec['result']['steps']}")
open(f"{BASE}/evidence_point3_videos.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
