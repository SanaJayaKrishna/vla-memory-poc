"""Live state shared by the sim server's HTTP thread and the evaluator loop (main thread).

The evaluator (omnigibson.eval.evaluator.BatchedEvaluator) builds its policy from a config
``_target_``. The sim server points that target at :class:`LivePolicy`, a subclass of the
evaluator's own ``WebsocketPolicy`` (the evaluator uses ``isinstance(..., WebsocketPolicy)`` for its
first query and its deadlines), so episodes keep the official reset, timeout and success logic.
LivePolicy only adds three things around each action query:

* it copies camera frames into :data:`LIVE` for the console's live view,
* it sends the current command as ``obs["prompt"]`` (read by poc/console/serve_b1k_prompt.py;
  the official serve_b1k.py ignores the extra key),
* it raises the evaluator's own ``PolicyTimeoutError`` when Stop is pressed, which ends the episode
  through the evaluator's normal failure path (recorded as a failure, result JSON still written).
"""

import math
import threading
import time

import cv2
import numpy as np
import torch as th

from omnigibson.eval.policies import WebsocketPolicy
from omnigibson.eval.utils.network_utils import PolicyTimeoutError


class LiveState:
    def __init__(self):
        self.lock = threading.Lock()
        self.state = "starting"  # starting | loading | idle | running | stopping | error
        self.message = ""
        self.prompt = ""
        self.prompt_log = []  # [{"step", "prompt", "time"}]
        self.stop_requested = False
        self.stop_reason = None  # "chain_end": a point-3 chain ended its own episode (not a console Stop)
        self.step = 0
        self.max_steps = None
        self.run_id = None
        self.last_run = None  # summary of the last finished run
        self.frames = {}  # name -> JPEG bytes
        self.frame_time = {}
        self.camera_keys = {}  # role -> flattened obs key prefix (without ::rgb)
        self.capture_every = 2  # steps between live frames (and follow-video frames)
        self.follow = None  # callable -> RGB uint8 image of the third-person camera
        self.follow_size = (960, 540)  # (W, H) of live follow frames and the follow video
        # Default: a little behind and above the robot. Far behind can land behind a wall or door; high
        # overhead can land inside a ceiling lamp (uniform grey image). Both are adjustable from the console.
        self.camera = {"mode": "follow", "distance": 0.7, "height": 2.1}  # follow | overhead
        self.follow_writer = None  # (container, stream) of the follow-camera video, or None
        self.info = {}  # task, instance, policy ... (set by the sim server)
        self.last_error = None
        self.started = time.time()
        self.tracer = None  # Tracer of the running episode (created at its first policy query)
        self.tracer_factory = None  # set by the sim server before each run
        self.start_ctl = None  # pm_memory.StartController of the running episode (start condition + memory)
        self.start_factory = None

    def get_start_ctl(self):
        if self.start_ctl is None and self.start_factory is not None:
            try:
                self.start_ctl = self.start_factory()
            except Exception as e:
                self.last_error = f"start setup: {e!r}"
            self.start_factory = None
        return self.start_ctl

    def get_tracer(self):
        if self.tracer is None and self.tracer_factory is not None:
            try:
                self.tracer = self.tracer_factory()
            except Exception as e:  # never let metrics break an episode
                self.last_error = f"trace setup: {e!r}"
            self.tracer_factory = None
        return self.tracer

    def set_prompt(self, prompt):
        prompt = (prompt or "").strip()
        with self.lock:
            if prompt and prompt != self.prompt:
                self.prompt = prompt
                self.prompt_log.append({"step": self.step, "prompt": prompt, "time": time.time()})

    def put_frame(self, name, rgb):
        ok, buf = cv2.imencode(".jpg", cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR), [cv2.IMWRITE_JPEG_QUALITY, 80])
        if ok:
            with self.lock:
                self.frames[name] = buf.tobytes()
                self.frame_time[name] = time.time()

    def get_frame(self, name):
        with self.lock:
            return self.frames.get(name)

    def status(self):
        with self.lock:
            return {
                "state": self.state,
                "message": self.message,
                "prompt": self.prompt,
                "prompt_log": list(self.prompt_log),
                "step": self.step,
                "max_steps": self.max_steps,
                "run_id": self.run_id,
                "last_run": self.last_run,
                "frames": {k: round(v, 3) for k, v in self.frame_time.items()},
                "last_error": self.last_error,
                "uptime_s": round(time.time() - self.started, 1),
                "info": dict(self.info),
                "camera": dict(self.camera),
                "start_phase": getattr(self.start_ctl, "phase", None),
                "start_events": list(getattr(self.start_ctl, "events", []) or [])[-6:],
            }


LIVE = LiveState()


def to_rgb(img):
    """Tensor/array (H, W, C) or (1, H, W, C), float or uint8 -> contiguous uint8 RGB."""
    a = img.detach().cpu().numpy() if isinstance(img, th.Tensor) else np.asarray(img)
    if a.ndim == 4:
        a = a[0]
    a = a[..., :3]
    if a.dtype != np.uint8:
        scale = 255.0 if float(a.max(initial=0.0)) <= 1.0 else 1.0
        a = np.clip(a * scale, 0, 255).astype(np.uint8)
    return np.ascontiguousarray(a)


def look_at_quat(eye, target):
    """World quaternion (x, y, z, w) for a USD camera (looks along -Z, +Y up) at @eye facing @target."""
    forward = target - eye
    forward = forward / (np.linalg.norm(forward) + 1e-9)
    world_up = np.array([0.0, 0.0, 1.0])
    right = np.cross(forward, world_up)
    right = right / (np.linalg.norm(right) + 1e-9)
    up = np.cross(right, forward)
    rot = np.stack([right, up, -forward], axis=1)  # columns: camera x, y, z axes in world
    # rotation matrix -> quaternion (x, y, z, w)
    m = rot
    trace = m[0, 0] + m[1, 1] + m[2, 2]
    if trace > 0:
        s = 0.5 / math.sqrt(trace + 1.0)
        w, x, y, z = 0.25 / s, (m[2, 1] - m[1, 2]) * s, (m[0, 2] - m[2, 0]) * s, (m[1, 0] - m[0, 1]) * s
    elif m[0, 0] > m[1, 1] and m[0, 0] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[0, 0] - m[1, 1] - m[2, 2])
        w, x, y, z = (m[2, 1] - m[1, 2]) / s, 0.25 * s, (m[0, 1] + m[1, 0]) / s, (m[0, 2] + m[2, 0]) / s
    elif m[1, 1] > m[2, 2]:
        s = 2.0 * math.sqrt(1.0 + m[1, 1] - m[0, 0] - m[2, 2])
        w, x, y, z = (m[0, 2] - m[2, 0]) / s, (m[0, 1] + m[1, 0]) / s, 0.25 * s, (m[1, 2] + m[2, 1]) / s
    else:
        s = 2.0 * math.sqrt(1.0 + m[2, 2] - m[0, 0] - m[1, 1])
        w, x, y, z = (m[1, 0] - m[0, 1]) / s, (m[0, 2] + m[2, 0]) / s, (m[1, 2] + m[2, 1]) / s, 0.25 * s
    q = np.array([x, y, z, w], dtype=np.float32)
    return q / np.linalg.norm(q)


class FollowCamera:
    """Third-person camera that tracks @robot (pose from LIVE.camera).

    follow:   behind the robot by `distance` m and `height` m above the floor, looking ahead of it
    overhead: `height` m above the robot, looking almost straight down (heading up in the image)

    A pose change reaches the rendered image only after two renders (see OmniGibson's simulator.step),
    so callers aim() first and read() after the next renders.
    """

    def __init__(self, robot, camera):
        self.robot, self.camera = robot, camera

    def aim(self):
        cam = LIVE.camera
        distance, height = float(cam.get("distance", 0.7)), float(cam.get("height", 2.1))
        pos, quat = self.robot.get_position_orientation()
        pos = pos.detach().cpu().numpy().astype(np.float64)
        x, y, z, w = [float(v) for v in quat.detach().cpu().numpy()]
        yaw = math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))
        heading = np.array([math.cos(yaw), math.sin(yaw), 0.0])
        ground = np.array([pos[0], pos[1], 0.0])
        if cam.get("mode") == "overhead":
            eye = ground + 0.05 * heading + np.array([0.0, 0.0, height])
            target = ground + 0.35 * heading
        else:
            eye = ground - distance * heading + np.array([0.0, 0.0, height])
            target = ground + 1.0 * heading + np.array([0.0, 0.0, 0.5])
        self.camera.set_position_orientation(
            position=th.tensor(eye, dtype=th.float32), orientation=th.tensor(look_at_quat(eye, target))
        )

    def read(self):
        obs, _ = self.camera.get_obs()
        img = to_rgb(obs["rgb"])
        w_out, h_out = LIVE.follow_size
        if img.shape[1] != w_out or img.shape[0] != h_out:
            img = cv2.resize(img, (w_out, h_out), interpolation=cv2.INTER_AREA)
        if float(img.std()) < 4.0:
            LIVE.last_error = (
                "third-person camera sees a uniform image: it is probably inside a lamp, wall or ceiling. "
                "Lower the height or change the distance/mode."
            )
        elif LIVE.last_error and LIVE.last_error.startswith("third-person camera sees"):
            LIVE.last_error = None
        return img


def capture(obs, write_follow_video=True):
    """Copy robot-camera frames from the evaluator's (batched) obs and one follow-camera frame."""
    for role, key in LIVE.camera_keys.items():
        img = obs.get(key + "::rgb") if obs is not None else None
        if img is not None:
            LIVE.put_frame(role, to_rgb(img))
    if LIVE.follow is not None:
        try:
            img = LIVE.follow.read()  # rendered from the pose set at the previous capture
            LIVE.follow.aim()  # pose for the next capture (two renders later)
            LIVE.put_frame("follow", img)
            if write_follow_video and LIVE.follow_writer is not None:
                from omnigibson.eval.utils.obs_utils import write_video

                write_video(np.expand_dims(img, 0), video_writer=LIVE.follow_writer, batch_size=1, mode="rgb")
        except Exception as e:  # never let the live view break an episode
            LIVE.last_error = f"follow camera: {e!r}"


def _np(x):
    return x.detach().cpu().numpy().astype(np.float64) if isinstance(x, th.Tensor) else np.asarray(x, dtype=np.float64)


def _pose(prim):
    """(position, quaternion xyzw) in the scene frame (= world for env 0)."""
    try:
        p, q = prim.get_position_orientation(frame="scene")
    except TypeError:
        p, q = prim.get_position_orientation()
    return _np(p), _np(q)


def _yaw(q):
    x, y, z, w = q
    return math.atan2(2.0 * (w * z + x * y), 1.0 - 2.0 * (y * y + z * z))


def _quat_to_mat(q):
    x, y, z, w = q
    return np.array(
        [
            [1 - 2 * (y * y + z * z), 2 * (x * y - z * w), 2 * (x * z + y * w)],
            [2 * (x * y + z * w), 1 - 2 * (x * x + z * z), 2 * (y * z - x * w)],
            [2 * (x * z - y * w), 2 * (y * z + x * w), 1 - 2 * (x * x + y * y)],
        ]
    )


class Tracer:
    """Ground-truth trace of an episode, for metrics the evaluator does not give.

    Every @every steps it records the robot's base pose and room, what each hand holds, and for every
    task object (from the BDDL object scope, minus floors and the agent): its position, its distance to
    the robot base, and whether it projects inside the head camera image. "In view" is geometric: it
    ignores occlusion by walls or furniture.

    Reach (the POC's primary metric, Reach@T): the first step at which an object is within @reach_m of
    the robot base AND in view.
    """

    def __init__(self, robot, scene, object_scope, head_sensor=None, every=10, reach_m=1.5, extra=None):
        self.robot, self.scene, self.head, self.every, self.reach_m = robot, scene, head_sensor, every, reach_m
        self.objects = {}
        for name, ent in object_scope.items():
            if name.startswith(("agent.", "floor.")) or ent is None:
                continue
            obj = getattr(ent, "wrapped_obj", None) or ent
            if hasattr(obj, "get_position_orientation") and not getattr(ent, "is_system", False):
                self.objects[name] = obj
        self.objects.update(extra or {})  # point 3: objects added from another task (sim_server --extra-json)
        self.by_obj_name = {getattr(o, "name", n): n for n, o in self.objects.items()}
        self.rows = []
        self.W = self.H = 224
        self.K = None
        if head_sensor is not None:
            try:
                self.W, self.H = int(head_sensor.image_width), int(head_sensor.image_height)
                self.K = _np(head_sensor.intrinsic_matrix)
            except Exception:
                self.K = None
        if self.K is None:  # assume a 90 degree horizontal field of view
            f = self.W / 2.0
            self.K = np.array([[f, 0, self.W / 2.0], [0, f, self.H / 2.0], [0, 0, 1]])

    def _room(self, xy):
        try:
            return self.scene.seg_map.get_room_instance_by_point(th.tensor(xy[:2], dtype=th.float32))
        except Exception:
            return None

    def _in_view(self, p, cam_p, cam_r):
        v = cam_r.T @ (p - cam_p)  # camera frame: x right, y up, looking along -z (USD convention)
        if v[2] > -0.05:
            return False
        u = self.K[0, 0] * v[0] / -v[2] + self.K[0, 2]
        w = self.K[1, 1] * -v[1] / -v[2] + self.K[1, 2]
        return bool(0 <= u < self.W and 0 <= w < self.H)

    def sample(self, step):
        try:
            pos, quat = _pose(self.robot)
            cam = None
            if self.head is not None:
                cp, cq = _pose(self.head)
                cam = (cp, _quat_to_mat(cq))
            grasp = {}
            for arm, obj in (getattr(self.robot, "_ag_obj_in_hand", None) or {}).items():
                if obj is not None:
                    grasp[arm] = self.by_obj_name.get(getattr(obj, "name", ""), getattr(obj, "name", "?"))
            row = {
                "step": int(step),
                "t": round(time.time(), 2),
                "x": round(float(pos[0]), 3),
                "y": round(float(pos[1]), 3),
                "yaw": round(math.degrees(_yaw(quat)), 1),
                "room": self._room(pos),
                "grasp": grasp,
                "obj": {},
            }
            for name, obj in self.objects.items():
                p, _ = _pose(obj)
                d = math.hypot(p[0] - pos[0], p[1] - pos[1])
                vis = self._in_view(p, *cam) if cam else None
                row["obj"][name] = [round(float(p[0]), 3), round(float(p[1]), 3), round(float(p[2]), 3), round(d, 3), vis]
            self.rows.append(row)
        except Exception as e:  # never let metrics break an episode
            LIVE.last_error = f"trace: {e!r}"

    def save(self, path):
        import json

        with open(path, "w") as f:
            for row in self.rows:
                f.write(json.dumps(row) + "\n")

    def summary(self):
        rows = self.rows
        if not rows:
            return {}
        rooms = []
        for r in rows:
            if r["room"] and (not rooms or rooms[-1] != r["room"]):
                rooms.append(r["room"])
        path = sum(math.hypot(b["x"] - a["x"], b["y"] - a["y"]) for a, b in zip(rows, rows[1:]))
        turn = sum(abs((b["yaw"] - a["yaw"] + 180) % 360 - 180) for a, b in zip(rows, rows[1:]))
        grasped = sorted({g for r in rows for g in r["grasp"].values()})
        objects = {}
        for name in self.objects:
            series = [(r["step"], r["obj"][name][3], r["obj"][name][4], r["obj"][name][2]) for r in rows if name in r["obj"]]
            if not series:
                continue
            min_d, min_step = min((d, s) for s, d, _, _ in series)
            objects[name] = {
                "start_dist": series[0][1],
                "start_in_view": series[0][2],
                "min_dist": min_d,
                "min_dist_step": min_step,
                "end_dist": series[-1][1],
                "first_near_step": next((s for s, d, _, _ in series if d <= self.reach_m), None),
                "first_in_view_step": next((s for s, _, v, _ in series if v), None),
                "reach_step": next((s for s, d, v, _ in series if d <= self.reach_m and v), None),
                "max_lift_m": round(max(z for *_, z in series) - series[0][3], 3),
                "grasped": name in grasped,
            }
        return {
            "every_steps": self.every,
            "reach_m": self.reach_m,
            "samples": len(rows),
            "start": {"x": rows[0]["x"], "y": rows[0]["y"], "yaw": rows[0]["yaw"], "room": rows[0]["room"]},
            "end": {"x": rows[-1]["x"], "y": rows[-1]["y"], "yaw": rows[-1]["yaw"], "room": rows[-1]["room"]},
            "rooms_visited": rooms,
            "path_m": round(path, 2),
            "turn_deg": round(turn, 1),
            "grasped": grasped,
            "objects": objects,
        }


class LivePolicy(WebsocketPolicy):
    """The evaluator's WebsocketPolicy plus live frames, a changeable prompt, a Stop button and a trace."""

    def forward(self, obs, *args, **kwargs):
        if LIVE.stop_requested:
            raise PolicyTimeoutError("stopped from the console")
        if LIVE.step % LIVE.capture_every == 0:
            capture(obs)
        tracer = LIVE.get_tracer()
        if tracer is not None and LIVE.step % tracer.every == 0:
            tracer.sample(LIVE.step)
        ctl = LIVE.get_start_ctl()
        if ctl is not None:
            ctl.observe(LIVE.step)
            if ctl.active():
                try:
                    action = ctl.act(LIVE.step)
                except Exception as e:  # a broken script must not hang the episode: hand over to the VLA
                    LIVE.last_error = f"start controller: {e!r}"
                    ctl.phase, ctl.handover_step, action = "policy", LIVE.step, None
                if action is not None:
                    LIVE.step += 1
                    return action
        request = dict(obs)
        request["prompt"] = LIVE.prompt
        action = super().forward(request, *args, **kwargs)
        LIVE.step += 1
        return action
