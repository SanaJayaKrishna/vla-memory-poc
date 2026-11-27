"""Offline replay of pm_memory._relocate for the tripod scene (no sim): which filter step kills every candidate?"""
import json, math, sys
import cv2, numpy as np
L = "/workspace/data/behavior/behavior-1k-assets/scenes/house_double_floor_upper/layout/"
RES, DEF = 0.1, 0.01
raw = cv2.imread(L + "floor_trav_0.png", cv2.IMREAD_GRAYSCALE)
size = int(raw.shape[0] * DEF / RES)
floor = cv2.resize(raw, (size, size)); floor[floor < 255] = 0
def w2m(x, y): return int(y / RES + size / 2.0), int(x / RES + size / 2.0)   # (row, col) after flip
def m2w(i, j): return (j - size / 2.0) * RES, (i - size / 2.0) * RES
train = np.asarray(json.load(open("/workspace/code/poc/console/placements.json"))["attach_a_camera_to_a_tripod"]["digital_camera.n.01_1"]["xy"])
rx, ry = float(sys.argv[1]), float(sys.argv[2])
others = [(-3.199, 1.13)]
print("map", raw.shape, "->", size, "robot cell", w2m(rx, ry), "floor at robot", floor[w2m(rx, ry)])
for rad in (5, 7):
    free = cv2.erode(floor, np.ones((rad, rad), np.uint8))
    ii, jj = np.where(free > 0)
    world = np.array([m2w(i, j) for i, j in zip(ii, jj)])
    r = np.hypot(world[:, 0] - rx, world[:, 1] - ry)
    k1 = (r >= 1.5) & (r <= 4.0)
    d_tr = np.min(np.linalg.norm(world[:, None] - train[None], axis=2), axis=1)
    k2 = k1 & np.all([np.hypot(world[:, 0] - ox, world[:, 1] - oy) >= 1.0 for ox, oy in others], axis=0)
    def clear(x, y):
        for s in np.linspace(0, 1, 40)[3:]:
            i, j = w2m(rx + s * (x - rx), ry + s * (y - ry))
            if not (0 <= i < size and 0 <= j < size) or floor[i, j] <= 0:
                return False
        return True
    for m in (2.0, 1.0):
        c = np.where(k2 & (d_tr >= m))[0]
        ok = [i for i in c if clear(*world[i])]
        print(f"erode {rad}px: free {len(world)} ring {k1.sum()} +objs {k2.sum()} +train>={m} {len(c)} +LOS {len(ok)}",
              (np.round(world[ok[0]], 2).tolist() if ok else ""))
# ASCII around robot: # blocked, . free, R robot, t training, T tripod
ci, cj = w2m(rx, ry)
tr = {w2m(*p) for p in train}
for i in range(ci + 45, ci - 46, -1):
    row = ""
    for j in range(cj - 45, cj + 46):
        if (i, j) == (ci, cj): row += "R"
        elif (i, j) == w2m(*others[0]): row += "T"
        elif (i, j) in tr: row += "t"
        elif 0 <= i < size and 0 <= j < size and floor[i, j] > 0: row += "."
        else: row += "#"
    print(row)
