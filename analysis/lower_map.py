"""Debug figure: lower house, rooms, free floor, home (radio start), poster usual/relocated, pass point, connectivity."""
import json
from collections import deque

import cv2
import numpy as np

A = "/workspace/data/behavior/behavior-1k-assets/"
L = A + "scenes/house_double_floor_lower/layout/"
RES, S = 0.1, 5
raw = cv2.imread(L + "floor_trav_0.png", 0)
size = int(raw.shape[0] * 0.01 / RES)
floor = cv2.resize(raw, (size, size)); floor[floor < 255] = 0
ins = cv2.resize(cv2.imread(L + "floor_insseg_0.png", 0), (size, size), interpolation=cv2.INTER_NEAREST)
def w2m(x, y): return int(round(y / RES + size / 2.0)), int(round(x / RES + size / 2.0))
def m2w(i, j): return (j - size / 2.0) * RES, (i - size / 2.0) * RES
pts = {"home": (4.90, 3.83), "poster_old": (7.98, 1.17), "poster_new": (8.75, 10.45), "pass": (7.25, 8.45),
       "stuck": (8.28, 1.89)}
ids = {k: int(ins[w2m(*v)]) for k, v in pts.items()}
print("size", size, "room ids at points", ids)
print("ids present", sorted(set(np.unique(ins).tolist())))
# erosion like OmniGibson (robot radius ~0.35 m -> 4 cells)
free = (floor > 0).astype(np.uint8)
er = cv2.erode(free, np.ones((7, 7), np.uint8))
def bfs(mask, start):
    d = np.full(mask.shape, -1, np.int32)
    q = deque([start]); d[start] = 0
    while q:
        i, j = q.popleft()
        for di, dj in ((1, 0), (-1, 0), (0, 1), (0, -1)):
            a, b = i + di, j + dj
            if 0 <= a < mask.shape[0] and 0 <= b < mask.shape[1] and mask[a, b] and d[a, b] < 0:
                d[a, b] = d[i, j] + 1; q.append((a, b))
    return d
h = w2m(*pts["home"])
if not er[h]:
    cand = np.argwhere(er > 0); k = np.argmin(np.hypot(cand[:, 0] - h[0], cand[:, 1] - h[1])); h = tuple(cand[k])
garden_id = None
d_all = bfs(er, h)
for gid in sorted(set(np.unique(ins).tolist()) - {0}):
    m = (ins == gid) & (er > 0)
    print("room id", gid, "free cells", int(m.sum()), "reachable from home (all rooms)", int((m & (d_all >= 0)).sum()))
# figure
indoor = np.isin(ins, [2, 3, 4, 6, 7]); rows = np.where(indoor.any(1))[0]; cols = np.where(indoor.any(0))[0]
r0, r1, c0, c1 = max(rows.min() - 25, 0), min(rows.max() + 25, size - 1), max(cols.min() - 25, 0), min(cols.max() + 25, size - 1)
H, W = (r1 - r0 + 1) * S, (c1 - c0 + 1) * S
img = np.full((H, W, 3), 255, np.uint8)
pal = [(230, 230, 230), (180, 220, 250), (200, 250, 200), (250, 220, 180), (230, 200, 250), (250, 250, 180), (200, 240, 240), (240, 200, 200), (210, 210, 255)]
for i in range(r0, r1 + 1):
    for j in range(c0, c1 + 1):
        x, y = (j - c0) * S, (r1 - i) * S
        if floor[i, j] == 0:
            col = (70, 70, 70)
        else:
            col = pal[int(ins[i, j]) % len(pal)]
            if er[i, j] and d_all[i, j] < 0:
                col = (60, 60, 230)  # free but unreachable from home
            elif not er[i, j]:
                col = tuple(int(c * 0.8) for c in col)
        cv2.rectangle(img, (x, y), (x + S - 1, y + S - 1), col, -1)
for gid in sorted(set(np.unique(ins).tolist()) - {0}):
    ij = np.argwhere(ins == gid)
    if len(ij):
        i, j = ij.mean(0)
        cv2.putText(img, str(gid), (int((j - c0) * S), int((r1 - i) * S)), cv2.FONT_HERSHEY_SIMPLEX, 0.6, (0, 0, 0), 2)
train = np.asarray(json.load(open("/workspace/code/poc/console/placements.json"))["hanging_pictures"]["poster.n.01_1"]["xy"])
def wp(x, y):
    i, j = y / RES + size / 2.0, x / RES + size / 2.0
    return int((j - c0) * S), int((r1 - i) * S)
for p in train:
    cv2.circle(img, wp(*p), 2, (200, 110, 30), -1)
for k, (x, y) in pts.items():
    cv2.circle(img, wp(x, y), 6, (0, 0, 200), -1); cv2.putText(img, k, wp(x + 0.2, y), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1)
cv2.imwrite("/workspace/outputs/lower_map_debug.png", img)
print("saved", img.shape)
