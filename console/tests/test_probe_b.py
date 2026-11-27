"""Offline test of probe B (target moved while the robot faces away). Run with a Python that has torch."""
import math, sys, types
import numpy as np
import torch as th

exec(open(sys.argv[2]).read().split("def run(")[0])  # stubs + fake Robot/Obj/Cam from test_start.py


class MovableObj(Obj):
    def set_position_orientation(self, position=None, orientation=None, frame="world"):
        self.p = th.as_tensor(position, dtype=th.float32)

    def keep_still(self):
        pass


def run_b(memory):
    robot, radio = Robot(), MovableObj([2.0, 1.0, 0.8])
    cam = M.HeadCamera.__new__(M.HeadCamera)
    cam.robot, cam.W, cam.H, cam.K = robot, 224, 224, np.array([[112.0, 0, 112], [0, 112.0, 112], [0, 0, 1]])
    cam.pose = Cam(robot).pose
    ctl = M.StartController(robot, {"radio_receiver.n.01_1": radio}, cam, mode="look_away",
                            target="radio_receiver.n.01_1", look_steps=60, memory=memory, move_target=True)
    for step in range(900):
        ctl.observe(step)
        if not ctl.active():
            break
        a = ctl.act(step)
        if a is None:
            break
        robot.apply(a)
    s = ctl.summary()
    ev = {e["event"]: e for e in s["events"]}
    print(f"{memory}: moved {ev['moved_target']['moved_m']} m, answer {s['answer']}, query error {ev['memory_query']['error_m']} m, "
          f"events {[e['event'] for e in s['events']]}")
    return s, ev


s, ev = run_b("M4"); assert ev["memory_query"]["error_m"] > 1.0  # stale: the old spot
s, ev = run_b("M5"); assert ev["memory_query"]["error_m"] < 1e-3  # oracle: the new spot
s, ev = run_b("M0"); assert s["answer"] is None
print("PROBE B TESTS PASS")
