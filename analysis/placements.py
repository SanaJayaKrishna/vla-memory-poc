"""Where were the task objects across the 300 training instances, and where are they in test instances 301/302?"""
import glob
import json
import math

import numpy as np

B = "/home/jk/docker/persistent_memory/workspace/data/behavior/2026-challenge-task-instances"
TASKS = {
    "turning_on_radio": ("house_double_floor_lower", ["radio_receiver.n.01_1"]),
    "hanging_pictures": ("house_double_floor_lower", ["poster.n.01_1", "wall_nail.n.01_1"]),
    "spraying_for_bugs": ("house_double_floor_lower", ["insectifuge__atomizer.n.01_1", "pot_plant.n.01_1", "pot_plant.n.01_2"]),
    "attach_a_camera_to_a_tripod": ("house_double_floor_upper", ["digital_camera.n.01_1", "camera_tripod.n.01_1"]),
    "clean_a_trumpet": ("house_double_floor_upper", ["scrub_brush.n.01_1", "cornet.n.01_1"]),
}


def load(split_dir, scene, task):
    out = {}
    for f in glob.glob(f"{B}/{split_dir}/{scene}/json/{scene}_task_{task}_instances/*-tro_state.json"):
        iid = int(f.split("_template")[0].rsplit("_", 1)[1])
        out[iid] = json.load(open(f))
    return out


summary = {}
for task, (scene, objs) in TASKS.items():
    tr, te = load("scenes", scene, task), load("scene_test/public", scene, task)
    print(f"\n== {task}: {len(tr)} training instances, test {sorted(te)[:2]}")
    rp = np.array([d["robot_poses"]["R1Pro"][0]["position"][:2] if isinstance(d["robot_poses"]["R1Pro"], list)
                   else d["robot_poses"]["R1Pro"]["position"][:2] for d in tr.values()], dtype=float) \
        if False else None
    summary[task] = {}
    for o in objs:
        P = np.array([d[o]["root_link"]["pos"] for d in tr.values() if o in d], dtype=float)
        mean = P.mean(0)
        spread = np.linalg.norm(P[:, :2] - mean[:2], axis=1)
        print(f"  {o}: train xy mean ({mean[0]:.2f},{mean[1]:.2f}) z {mean[2]:.2f}; distance from mean: "
              f"median {np.median(spread):.2f} m, 95% {np.percentile(spread, 95):.2f} m, max {spread.max():.2f} m; "
              f"x range {P[:,0].min():.2f}..{P[:,0].max():.2f}, y range {P[:,1].min():.2f}..{P[:,1].max():.2f}")
        for iid in (301, 302):
            if iid in te and o in te[iid]:
                q = np.array(te[iid][o]["root_link"]["pos"], dtype=float)
                nn = np.linalg.norm(P[:, :2] - q[:2], axis=1).min()
                print(f"     test {iid}: ({q[0]:.2f},{q[1]:.2f}) {np.linalg.norm(q[:2]-mean[:2]):.2f} m from train mean, "
                      f"nearest training placement {nn:.2f} m")
        summary[task][o] = {"mean": mean.tolist(), "p95_m": float(np.percentile(spread, 95)), "max_m": float(spread.max()),
                            "xy": P[:, :2].tolist()}
    k = list(tr.values())[0]["robot_poses"]["R1Pro"]
    print("  robot_poses R1Pro sample:", str(k)[:160])
json.dump(summary, open("/tmp/placements.json", "w"))
