"""Offline test of pm_memory.StartController with a fake robot (no simulator). Run with a Python that has torch."""
import math, sys, types
import numpy as np
import torch as th

for m in ("omnigibson", "omnigibson.eval", "omnigibson.eval.policies", "omnigibson.eval.utils",
          "omnigibson.eval.utils.network_utils", "omnigibson.controllers", "omnigibson.controllers.controller_view",
          "omnigibson.utils", "omnigibson.utils.sampling_utils"):
    sys.modules[m] = types.ModuleType(m)
sys.modules["omnigibson.eval.policies"].WebsocketPolicy = object
sys.modules["omnigibson.eval.utils.network_utils"].PolicyTimeoutError = RuntimeError
sys.modules["omnigibson.utils.sampling_utils"].raytest = lambda a, b: {"hit": False}


class CV:
    @staticmethod
    def compute_no_op_action(group, idx):
        return th.zeros({"base": 3, "trunk": 4, "arm_left": 7, "gripper_left": 1, "arm_right": 7, "gripper_right": 1}[group])


sys.modules["omnigibson.controllers.controller_view"].ControllerView = CV
sys.path.insert(0, sys.argv[1])
import pm_memory as M  # noqa: E402


def q(yaw):
    return th.tensor([0, 0, math.sin(yaw / 2), math.cos(yaw / 2)], dtype=th.float32)


class Robot:
    action_dim = 23
    controllers = {k: (k, 0) for k in ("base", "trunk", "arm_left", "gripper_left", "arm_right", "gripper_right")}
    prim_path = "/World/robot_r1"

    def __init__(self):
        self.pos, self.yaw = th.tensor([0.0, 0.0, 0.0]), 0.3
        o, self.controller_action_idx = 0, {}
        for k, n in (("base", 3), ("trunk", 4), ("arm_left", 7), ("gripper_left", 1), ("arm_right", 7), ("gripper_right", 1)):
            self.controller_action_idx[k] = th.arange(o, o + n); o += n

    def get_position_orientation(self, frame="world"):
        return self.pos, q(self.yaw)

    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        x, y, z, w = orientation.tolist()
        self.yaw = math.atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z))

    def apply(self, action):  # one sim step at 30 Hz: base wz in rad/s
        self.yaw += float(action[0, 2]) / 30.0


class Obj:
    prim_path = "/World/radio"

    def __init__(self, p):
        self.p = th.tensor(p, dtype=th.float32)

    def get_position_orientation(self, frame="world"):
        return self.p, q(0)


class Cam:  # head camera = robot pose at 1.5 m, looking along the robot heading
    def __init__(self, robot):
        self.robot = robot

    def pose(self):
        f = np.array([math.cos(self.robot.yaw), math.sin(self.robot.yaw), 0.0])
        z = -f; up = np.array([0, 0, 1.0]); x = np.cross(up, z); x /= np.linalg.norm(x); y = np.cross(z, x)
        return np.array([0, 0, 1.5]), np.stack([x, y, z], axis=1)


def run(mode, memory, steps=900):
    robot, radio = Robot(), Obj([2.0, 1.0, 0.8])
    cam = M.HeadCamera.__new__(M.HeadCamera)
    cam.robot, cam.W, cam.H, cam.K = robot, 224, 224, np.array([[112.0, 0, 112], [0, 112.0, 112], [0, 0, 1]])
    cam.pose = Cam(robot).pose
    ctl = M.StartController(robot, {"radio_receiver.n.01_1": radio}, cam, mode=mode, target="radio_receiver.n.01_1",
                            look_steps=60, memory=memory)
    for step in range(steps):
        ctl.observe(step)
        if not ctl.active():
            break
        a = ctl.act(step)
        if a is None:
            break
        assert a.shape == (1, 23)
        robot.apply(a)
    face = math.degrees(math.atan2(1.0, 2.0))
    s = ctl.summary()
    print(f"{mode:10s} {memory}: handover at step {s['handover_step']}, final yaw {math.degrees(M._wrap(robot.yaw)):7.1f} "
          f"(face={face:.1f}), answer={s['answer']}, events={[e['event'] for e in s['events']]}")
    return s, math.degrees(M._wrap(robot.yaw)), face


s, yaw, face = run("face", "M0"); assert abs(yaw - face) < 1 and s["handover_step"] == 1
s, yaw, face = run("away", "M0"); assert abs(abs(M._wrap(math.radians(yaw - face))) - math.pi) < 0.02
s, yaw, face = run("look_away", "M0"); assert s["answer"] is None and abs(abs(M._wrap(math.radians(yaw - face))) - math.pi) < 0.15
s, yaw, face = run("look_away", "M5"); assert s["answer"] is not None and abs(yaw - face) < 8
s, yaw, face = run("look_away", "M4"); assert s["answer"] is not None and abs(yaw - face) < 8, s
assert s["memory_stats"]["nodes"]["radio_receiver.n.01_1"]["views"] > 5
print("START CONTROLLER TESTS PASS")
