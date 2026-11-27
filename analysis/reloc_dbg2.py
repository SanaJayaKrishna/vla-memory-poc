"""Offline replay of pm_memory._relocate for the tripod scene, with the room filter (bedroom_0 only)."""
import json, sys
import cv2, numpy as np
A = "/workspace/data/behavior/behavior-1k-assets/"
L = A + "scenes/house_double_floor_upper/layout/"
RES = 0.1
raw = cv2.imread(L + "floor_trav_0.png", cv2.IMREAD_GRAYSCALE)
size = int(raw.shape[0] * 0.01 / RES)
floor = cv2.resize(raw, (size, size)); floor[floor < 255] = 0
ins = cv2.resize(cv2.imread(L + "floor_insseg_0.png", 0), (size, size), interpolation=cv2.INTER_NEAREST)
sem = cv2.resize(cv2.imread(L + "floor_semseg_0.png", 0), (size, size), interpolation=cv2.INTER_NEAREST)
cats = [l.rstrip() for l in open(A + "metadata/room_categories.txt")]
names, seen = {}, {}
for iid in np.unique(ins):
    if iid == 0: continue
    x, y = np.where(ins == iid)
    s = cats[sem[x[0], y[0]] - 1]
    names[f"{s}_{seen.get(s, 0)}"] = iid; seen[s] = seen.get(s, 0) + 1
print("rooms:", names)
bed = ins == names["bedroom_0"]
def w2m(x, y): return int(y / RES + size / 2.0), int(x / RES + size / 2.0)
def m2w(i, j): return (j - size / 2.0) * RES, (i - size / 2.0) * RES
train = np.asarray(json.load(open("/workspace/code/poc/console/placements.json"))["attach_a_camera_to_a_tripod"]["digital_camera.n.01_1"]["xy"])
rx, ry = float(sys.argv[1]), float(sys.argv[2])
others = [(-3.199, 1.13)]
print("bedroom cells", bed.sum(), "bedroom free floor", (bed & (floor > 0)).sum())
for rad in (4, 5, 6, 7):
    free = cv2.erode(floor, np.ones((rad, rad), np.uint8))
    ii, jj = np.where((free > 0) & bed)
    world = np.array([m2w(i, j) for i, j in zip(ii, jj)])
    r = np.hypot(world[:, 0] - rx, world[:, 1] - ry)
    k = (r >= 1.5) & (r <= 4.0)
    k &= np.all([np.hypot(world[:, 0] - ox, world[:, 1] - oy) >= 1.0 for ox, oy in others], axis=0)
    d_tr = np.min(np.linalg.norm(world[:, None] - train[None], axis=2), axis=1)
    def clear(x, y):
        for s in np.linspace(0, 1, 40)[3:]:
            i, j = w2m(rx + s * (x - rx), ry + s * (y - ry))
            if not (0 <= i < size and 0 <= j < size) or floor[i, j] <= 0:
                return False
        return True
    out = [f"erode {rad}px: bedroom free {len(world)} in range {k.sum()}"]
    for m in (2.0, 1.0):
        c = np.where(k & (d_tr >= m))[0]
        out.append(f">= {m} m from training {len(c)}, with LOS {sum(clear(*world[i]) for i in c)}")
    print(" | ".join(out))
    if rad == 5:
        cand = {(i, j) for (i, j), kk, d in zip(zip(ii, jj), k, d_tr) if kk and d >= 1.0}
        trainfree = {(i, j) for (i, j), d in zip(zip(ii, jj), d_tr) if d < 1.0}
ci, cj = w2m(rx, ry)
tr = {w2m(*p) for p in train}
rows = np.where(bed.any(1))[0]; cols = np.where(bed.any(0))[0]
print("bedroom bbox rows", rows.min(), rows.max(), "cols", cols.min(), cols.max(), "robot", ci, cj)
for i in range(rows.max() + 1, rows.min() - 2, -1):
    s = ""
    for j in range(cols.min() - 1, cols.max() + 2):
        if (i, j) == (ci, cj): s += "R"
        elif (i, j) == w2m(*others[0]): s += "T"
        elif (i, j) in tr: s += "t"
        elif (i, j) in cand: s += "c"
        elif bed[i, j] and floor[i, j] > 0: s += "."
        elif bed[i, j]: s += "#"
        elif floor[i, j] > 0: s += ","
        else: s += " "
    print(s)
