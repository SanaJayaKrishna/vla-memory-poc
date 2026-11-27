"""Write the run list for p2_videos.sh from /tmp/p2_compare.json: '<name> <run_id> <steps>' per line."""
import json
T = json.load(open("/tmp/p2_compare.json"))
NAMES = {"p2": "A_outview", "p2m": "B_moved", "p2mi": "C_moved_inview"}
out = []
for t in T:
    task, i = t["key"].rsplit("_i", 1)
    for k, n in NAMES.items():
        r = t.get(k)
        if r and r.get("steps"):
            out.append(f"{n}_{task}_{301 + int(i)} {r['run_id']} {r['steps']}")
open("/home/jk/docker/persistent_memory/workspace/outputs/evidence_point2_videos.txt", "w").write("\n".join(out) + "\n")
print("\n".join(out))
