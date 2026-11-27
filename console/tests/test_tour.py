"""Offline test of the tour mode (Step 6 / V3) with a fake two-room house. Run with a Python that has torch."""
import math, sys, types
import numpy as np
import torch as th

exec(open(sys.argv[2]).read().split("def run(")[0])  # reuse stubs + fake Robot/Obj/Cam from test_start.py


class SegMap:  # 10 m x 10 m at 0.1 m: kitchen x < 5, living_room x >= 5
    def __init__(self):
        self.room_ins_map = th.zeros((100, 100), dtype=th.int32)
        self.room_ins_map[:, :50] = 1  # map index (row=y, col=x) after the flip in map_to_world
        self.room_ins_map[:, 50:] = 2
        self.room_ins_name_to_ins_id = {"kitchen_0": 1, "living_room_0": 2}

    def map_to_world(self, ij):  # (row, col) -> (x, y), like OmniGibson's flip
        return th.flip(ij * 0.1, dims=(ij.dim() - 1,))

    def get_room_instance_by_point(self, xy):
        return "kitchen_0" if float(xy[0]) < 5 else "living_room_0"


class TravMap:
    floor_map = [th.full((100, 100), 255, dtype=th.uint8)]
    floor_map[0][45:56, 75:86] = 0  # a 1 m table under the radio at (8, 5): not traversable

    def map_to_world(self, ij):
        return th.flip(ij * 0.1, dims=(ij.dim() - 1,))

    def _erode_trav_map(self, m, robot=None):
        m = m.clone(); m[:, :3] = 0; m[:, -3:] = 0; m[:3, :] = 0; m[-3:, :] = 0
        return m

    def world_to_map(self, xy):
        return th.flip(th.as_tensor(xy) / 0.1, dims=(0,)).round().int()

    def get_shortest_path(self, floor, source_world, target_world, entire_path=False, robot=None):
        free = self._erode_trav_map(self.floor_map[0])
        for w in (source_world, target_world):  # like OmniGibson's astar: both ends must be traversable
            i, j = (int(v) for v in self.world_to_map(th.as_tensor(w, dtype=th.float32)))
            if not float(free[i, j]) > 0:
                return None, None
        a, b = np.asarray(source_world, float), np.asarray(target_world, float)
        n = max(2, int(np.linalg.norm(b - a) / 0.2))
        return th.tensor(np.linspace(a, b, n), dtype=th.float32), float(np.linalg.norm(b - a))


class Robot2(Robot):
    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        if position is not None:
            self.pos = th.as_tensor(position, dtype=th.float32)
        super().set_position_orientation(orientation=orientation)

    def apply(self, action):  # base [vx, vy] in the robot frame (0.75 m/s per unit), wz in rad/s
        vx, vy, wz = (float(v) for v in action[0, :3])
        c, s = math.cos(self.yaw), math.sin(self.yaw)
        self.pos = self.pos + th.tensor([(c * vx - s * vy) * 0.75 / 30, (s * vx + c * vy) * 0.75 / 30, 0.0])
        self.yaw += wz / 30.0


def run_tour(memory):
    robot, radio = Robot2(), Obj([8.0, 5.0, 0.8])
    robot.pos = th.tensor([7.0, 4.0, 0.0])
    cam = M.HeadCamera.__new__(M.HeadCamera)
    cam.robot, cam.W, cam.H, cam.K = robot, 224, 224, np.array([[112.0, 0, 112], [0, 112.0, 112], [0, 0, 1]])

    def pose():
        f = np.array([math.cos(robot.yaw), math.sin(robot.yaw), 0.0])
        z = -f; up = np.array([0, 0, 1.0]); x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        return np.array([float(robot.pos[0]), float(robot.pos[1]), 1.5]), np.stack([x, y, z], axis=1)

    cam.pose = pose
    scene = types.SimpleNamespace(seg_map=SegMap(), trav_map=TravMap())
    ctl = M.StartController(robot, {"radio_receiver.n.01_1": radio}, cam, mode="tour", target="radio_receiver.n.01_1",
                            memory=memory, scene=scene, rooms=["kitchen_0", "living_room_0"])
    for step in range(4000):
        ctl.observe(step)
        if not ctl.active():
            break
        a = ctl.act(step)
        if a is None:
            break
        robot.apply(a)
    s = ctl.summary()
    d = math.hypot(float(robot.pos[0]) - 8, float(robot.pos[1]) - 5)
    facing = math.degrees(M._wrap(math.atan2(5 - float(robot.pos[1]), 8 - float(robot.pos[0])) - robot.yaw))
    print(f"tour {memory}: handover {s['handover_step']}, final dist {d:.2f} m, heading error {facing:.1f} deg, "
          f"events {[e['event'] for e in s['events']]}")
    return s, d, facing


s, d, f = run_tour("M0"); assert s["answer"] is None and d > 3, (d, s)
s, d, f = run_tour("M5"); assert s["answer"] is not None and d <= 1.1 and abs(f) < 8, (d, f)
s, d, f = run_tour("M4"); assert s["answer"] is not None and d <= 1.1 and abs(f) < 8, (d, f, s["memory_stats"])
ev = {e["event"]: e for e in s["events"]}
assert ev["start_room"]["room"] == "kitchen_0" and ev["start_room"]["target_room"] == "living_room_0"
print("TOUR TESTS PASS")
