"""Figure: the tripod task's bedroom, the camera's 300 training placements, and the robot - why no relocation spot exists."""
import json
import cv2, numpy as np
A = "/workspace/data/behavior/behavior-1k-assets/"
L = A + "scenes/house_double_floor_upper/layout/"
RES, S = 0.1, 12  # 0.1 m cells, 12 px per cell
raw = cv2.imread(L + "floor_trav_0.png", 0)
size = int(raw.shape[0] * 0.01 / RES)
floor = cv2.resize(raw, (size, size)); floor[floor < 255] = 0
ins = cv2.resize(cv2.imread(L + "floor_insseg_0.png", 0), (size, size), interpolation=cv2.INTER_NEAREST)
bed = ins == 4  # bedroom_0 (checked: rooms {'bathroom_0': 2, 'bedroom_0': 4, 'bedroom_1': 5, 'bedroom_2': 6, 'living_room_0': 7})
def w2m(x, y): return int(y / RES + size / 2.0), int(x / RES + size / 2.0)
def m2w(i, j): return (j - size / 2.0) * RES, (i - size / 2.0) * RES
train = np.asarray(json.load(open("/workspace/code/poc/console/placements.json"))["attach_a_camera_to_a_tripod"]["digital_camera.n.01_1"]["xy"])
robot, cam, tripod = (-4.516, 1.635), (-3.449, 0.436), (-3.199, 1.13)
rows = np.where(bed.any(1))[0]; cols = np.where(bed.any(0))[0]
r0, r1, c0, c1 = rows.min() - 1, rows.max() + 1, cols.min() - 1, cols.max() + 1
# keep only the part with free floor (the bedroom map has a tall blocked band at the top)
fr = np.where((bed & (floor > 0)).any(1))[0]; r0, r1 = fr.min() - 2, fr.max() + 2
H, W = (r1 - r0 + 1) * S, (c1 - c0 + 1) * S
pad_t, pad_b = 60, 40
WW = 840
img = np.full((H + pad_t + pad_b, WW, 3), 255, np.uint8)
def px(i, j): return (j - c0) * S, pad_t + (r1 - i) * S  # top-left of cell, +y up
free_cells = [(i, j) for i in range(r0, r1 + 1) for j in range(c0, c1 + 1) if bed[i, j] and floor[i, j] > 0]
far = 0
for i in range(r0, r1 + 1):
    for j in range(c0, c1 + 1):
        x, y = px(i, j)
        if bed[i, j] and floor[i, j] > 0:
            col = (236, 236, 236)
            wx, wy = m2w(i, j)
            if np.min(np.hypot(train[:, 0] - wx, train[:, 1] - wy)) >= 1.0:
                col, far = (120, 200, 250), far + 1
        elif bed[i, j]:
            col = (90, 90, 90)  # furniture / wall inside the room
        else:
            col = (200, 200, 200) if floor[i, j] > 0 else (90, 90, 90)
        cv2.rectangle(img, (x, y), (x + S - 1, y + S - 1), col, -1)
def wpx(x, y):
    i, j = y / RES + size / 2.0, x / RES + size / 2.0
    return int((j - c0) * S), int(pad_t + (r1 + 1 - i) * S)
for p in train:
    cv2.circle(img, wpx(*p), 3, (200, 110, 30), -1, cv2.LINE_AA)
for (x, y), col, lab in ((robot, (40, 40, 210), "robot"), (cam, (40, 160, 40), "camera"), (tripod, (0, 0, 0), "tripod")):
    p = wpx(x, y)
    cv2.circle(img, p, 8, (255, 255, 255), -1, cv2.LINE_AA)
    cv2.circle(img, p, 6, col, -1, cv2.LINE_AA)
    cv2.putText(img, lab, (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 3, cv2.LINE_AA)
    cv2.putText(img, lab, (p[0] + 10, p[1] - 8), cv2.FONT_HERSHEY_SIMPLEX, 0.5, col, 1, cv2.LINE_AA)
# 1 m scale bar
x0, y0 = 10, pad_t + H + 22
cv2.line(img, (x0, y0), (x0 + 10 * S, y0), (0, 0, 0), 2)
cv2.putText(img, "1 m", (x0 + 10 * S + 6, y0 + 5), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (0, 0, 0), 1, cv2.LINE_AA)
t = ["Tripod task, the robot's room (bedroom_0), top view: the camera's 300 training placements",
     f"cover it. Free floor cells >= 1 m from every placement: {far} of {len(free_cells)}, all against walls or furniture."]
for k, s_ in enumerate(t):
    cv2.putText(img, s_, (8, 24 + 22 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (0, 0, 0), 1, cv2.LINE_AA)
lx, ly = W + 20, pad_t + 10
items = [((200, 110, 30), "dot", "training placement of the camera"), ((120, 200, 250), "sq", "free floor >= 1 m from all of them"),
         ((236, 236, 236), "sq", "free floor"), ((90, 90, 90), "sq", "furniture / walls"),
         ((200, 200, 200), "sq", "floor of other rooms"), ((40, 40, 210), "dot", "robot at the start"),
         ((40, 160, 40), "dot", "camera (instance place)"), ((0, 0, 0), "dot", "tripod")]
for k, (col, kind, lab) in enumerate(items):
    y = ly + 26 * k
    if kind == "dot":
        cv2.circle(img, (lx + 7, y + 7), 6, col, -1, cv2.LINE_AA)
    else:
        cv2.rectangle(img, (lx, y), (lx + 14, y + 14), col, -1); cv2.rectangle(img, (lx, y), (lx + 14, y + 14), (150, 150, 150), 1)
    cv2.putText(img, lab, (lx + 22, y + 12), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
for k, s_ in enumerate(["The relocation also needs the robot", "base to fit (eroded floor) and the", "spot 1.5-4 m from the robot:",
                        "no cell in this room passes."]):
    cv2.putText(img, s_, (lx, ly + 26 * len(items) + 20 + 20 * k), cv2.FONT_HERSHEY_SIMPLEX, 0.45, (40, 40, 40), 1, cv2.LINE_AA)
cv2.imwrite("/workspace/outputs/evidence_point2/tripod_no_free_spot.png", img)
print("far cells", far, "free", len(free_cells), img.shape)
