"""Scripted start conditions and memory blocks for the POC (Steps 4, 5 and 7), inside the sim server.

Start conditions (plan §4), set per run with POST /run {"start": {"mode": ..., "target": <BDDL name>, ...}}:
  default     the benchmark's start pose, unchanged
  face        V0: before the first observation, turn the robot in place to face the target. With "face_with"
              (more task objects), it faces the middle of the angular spread of all of them when that spread
              fits in `fit_deg` (default 70°), else the target alone (the run's events record which)
  away        V1: turn it to face away (+180°): the target is out of view and was never seen
  look_away   V2: face the target (or, with "face_with", the same aim as face), hold still for `look_steps`
              steps, then turn 180° with the base (velocity commands, so the turn takes real steps and the memory
              sees it), then hand over
  tour        V3 (Step 6): the robot visits every loaded room (teleported to the most central free spot of the
              room) and turns 360° there, so the memory sees the house. Then it is placed in the loaded room
              farthest from the target, facing away from it, and the memory is asked where the target is. With
              an answer, the controller follows an A* path on the traversability map towards it (holonomic base
              velocity commands), stops ~1 m away, turns to face it and hands over.

Memory blocks (plan §5) observe the episode from the head camera. At hand-over the proxy asks the block
where the target is. If it answers, a controller turns the robot until it faces that point, then hands
over to the VLA. The VLA never sees the memory: memory reaches π0.5 through navigation (plan §2).
  M0  none
  M5  oracle: the true target position from the simulator (upper bound; build first)
  M4  3D object map: every task object the head camera sees (inside the image AND not occluded: a ray from
      the camera reaches the object first) is stored with its position, first/last-seen step and view count.
      Ground-truth perception on purpose: it tests the memory structure, not a detector.

For V2 the controller only rotates in place (the robot stays where it saw the target); for the tour it drives.

Relocation (point 2/3, 19 Nov), "relocate": {"min_train_m": 2.0, "min_robot_m": 1.5, "max_robot_m": 4.0}:
before the robot looks, the target is put on free floor in the loaded rooms, at least `min_train_m` from every
place it had in the 300 training instances (placements.json, from the instance files), about as far from the robot
as it was, with a clear floor line of sight, >= 1 m from the other task objects (if no such spot exists, the
margin is halved once and the event says so: min_train_used_m). The policy then cannot find it from
where it usually was in training (a learned habit); only what it saw in this episode says where it is.

Chain (point 3, 20 Nov), mode "chain": one episode = three parts.
  C#1  the controller drives the robot from its benchmark start past the C#3 object (moved, before the drive, to free
       floor >= `min_train_m` from every training place of that object, out of sight of the C#2 area), looks at it for
       `look_steps`, and drives back to the start, facing the C#2 object
  C#2  Comet does the loaded task (the run's prompt) until it grasps the C#2 object (+ `c2_hold_steps`) or
       `c2_max_steps` pass
  C#3  the controller lets go of anything held, switches the command to C#3's, asks the memory where the C#3 object
       is, drives there (point answer: to ~1 m and faces it; view answer: to the viewpoint, same heading; room answer:
       to the room's central free spot) and hands over to Comet for the rest of `c3_steps`, then ends the episode.
Memory blocks for chains observe the whole episode and do not know which object C#3 will ask for:
  M0  none                      M5  oracle (true position)
  M4  object map: every object in the scene the head camera sees (ground-truth visibility), queried by category
  M3  picture memory: a head-camera frame every `every` steps with the camera pose, embedded with CLIP (clip_server.py);
      the C#3 query text picks the best frame; the answer is where the camera stood and which way it looked
  M6  room memory: as M4, but it answers only the room the object was seen in
"""

import base64
import json
import math
import os
import time
import urllib.request

import numpy as np
import torch as th

from pm_live import LIVE, _pose, _quat_to_mat, _yaw


def _wrap(a):
    return (a + math.pi) % (2 * math.pi) - math.pi


def _quat_from_yaw(yaw):
    return th.tensor([0.0, 0.0, math.sin(yaw / 2), math.cos(yaw / 2)], dtype=th.float32)


def no_op_action(robot):
    """Action that holds every joint where it is (OmniGibson's per-controller no-op), base velocity 0."""
    from omnigibson.controllers.controller_view import ControllerView

    action = th.zeros(robot.action_dim, dtype=th.float32)
    for name, (group_key, idx) in robot.controllers.items():
        part = th.as_tensor(ControllerView.compute_no_op_action(group_key, idx), dtype=th.float32).cpu()
        action[robot.controller_action_idx[name].cpu()] = part
    return action


class HeadCamera:
    """Projection and occlusion tests from the robot's head camera (world frame)."""

    def __init__(self, sensor, robot):
        self.sensor, self.robot = sensor, robot
        try:
            self.W, self.H = int(sensor.image_width), int(sensor.image_height)
            self.K = np.asarray(sensor.intrinsic_matrix.cpu() if hasattr(sensor.intrinsic_matrix, "cpu")
                                else sensor.intrinsic_matrix, dtype=np.float64)  # fmt: skip
        except Exception:
            self.W = self.H = 224
            self.K = np.array([[112.0, 0, 112], [0, 112.0, 112], [0, 0, 1]])

    def pose(self):
        p, q = self.sensor.get_position_orientation()
        p = p.detach().cpu().numpy().astype(np.float64)
        return p, _quat_to_mat(q.detach().cpu().numpy().astype(np.float64))

    def in_image(self, p, cam=None):
        cp, cr = cam or self.pose()
        v = cr.T @ (np.asarray(p, dtype=np.float64) - cp)
        if v[2] > -0.05:
            return False
        u = self.K[0, 0] * v[0] / -v[2] + self.K[0, 2]
        w = self.K[1, 1] * -v[1] / -v[2] + self.K[1, 2]
        return bool(0 <= u < self.W and 0 <= w < self.H)

    def visible(self, obj, cam=None):
        """In the image and the first thing a ray from the camera hits on the way to the object's centre."""
        from omnigibson.utils.sampling_utils import raytest

        cp, cr = cam or self.pose()
        p = obj.get_position_orientation()[0].detach().cpu().numpy().astype(np.float64)
        if not self.in_image(p, (cp, cr)):
            return False
        d = p - cp
        dist = float(np.linalg.norm(d))
        if dist < 0.2:
            return True
        start = cp + d / dist * 0.15  # start just in front of the lens, outside the head's own collision
        hit = raytest(th.tensor(start, dtype=th.float32), th.tensor(p, dtype=th.float32))
        if not hit.get("hit"):
            return True
        body = str(hit.get("rigidBody") or hit.get("collision") or "")
        if body.startswith(str(obj.prim_path)):
            return True
        robot_path = str(self.robot.prim_path)
        if body.startswith(robot_path):  # own arm in front of the camera: real occlusion
            return False
        return float(hit.get("distance", 0.0)) >= dist - 0.15 - 0.05


class Memory:
    name = "M0"

    def write(self, step, cam):
        pass

    def query(self, target):
        return None

    def stats(self):
        return {}


class OracleMemory(Memory):
    name = "M5"

    def __init__(self, objects):
        self.objects = objects

    def query(self, target):
        obj = self.objects.get(target)
        return None if obj is None else obj.get_position_orientation()[0].detach().cpu().numpy().tolist()


class ObjectMapMemory(Memory):
    name = "M4"

    def __init__(self, objects, camera):
        self.objects, self.camera = objects, camera
        self.nodes = {}  # BDDL name -> {"pos", "first_seen", "last_seen", "views"}
        self.writes = 0

    def write(self, step, cam):
        self.writes += 1
        for name, obj in self.objects.items():
            try:
                if self.camera.visible(obj, cam):
                    p = obj.get_position_orientation()[0].detach().cpu().numpy().round(3).tolist()
                    node = self.nodes.setdefault(name, {"first_seen": step, "views": 0})
                    node.update(pos=p, last_seen=step, views=node["views"] + 1)
            except Exception as e:
                LIVE.last_error = f"M4 write: {e!r}"

    def query(self, target):
        node = self.nodes.get(target)
        return None if node is None else node["pos"]

    def stats(self):
        return {"writes": self.writes, "nodes": self.nodes, "bytes": len(str(self.nodes))}


def room_points(scene, robot, rooms):
    """{room: [x, y]}: the free cell (traversability map eroded by the robot size) nearest to each room's centroid."""
    seg, trav = scene.seg_map, scene.trav_map
    free = trav._erode_trav_map(th.clone(trav.floor_map[0]), robot=robot)
    out = {}
    for room in rooms:
        ins = seg.room_ins_name_to_ins_id.get(room)
        if ins is None:
            continue
        idx = th.stack(th.where(seg.room_ins_map == ins), dim=1)
        if idx.shape[0] == 0:
            continue
        world = seg.map_to_world(idx.float())
        order = th.argsort(th.norm(world - world.mean(0), dim=1))
        for w in world[order][:5000]:
            m = trav.world_to_map(w)
            i, j = int(m[0]), int(m[1])
            if 0 <= i < free.shape[0] and 0 <= j < free.shape[1] and float(free[i, j]) > 0:
                out[room] = [float(w[0]), float(w[1])]
                break
    return out


def nearest_free(scene, robot, xy):
    """The free cell (eroded traversability map) nearest to @xy, as [x, y]; A* needs both path ends traversable,
    and a remembered object usually sits on furniture."""
    trav = scene.trav_map
    free = trav._erode_trav_map(th.clone(trav.floor_map[0]), robot=robot)
    cells = th.stack(th.where(free > 0), dim=1)
    if cells.shape[0] == 0:
        return None
    world = trav.map_to_world(cells.float())
    i = int(th.argmin(th.norm(world - th.tensor([float(xy[0]), float(xy[1])]), dim=1)))
    return [float(world[i][0]), float(world[i][1])]


def make_memory(kind, objects, camera):
    kind = (kind or "M0").upper()
    if kind == "M5":
        return OracleMemory(objects)
    if kind == "M4":
        return ObjectMapMemory(objects, camera)
    return Memory()


# ---------------------------------------------------------------- memory blocks for chains (point 3)
# Answers are dicts: {"kind": "point", "xy": [x, y], "z": z} | {"kind": "view", "xy", "yaw"} | {"kind": "room", "room", "xy"}

STRUCTURE = {"walls", "floors", "ceilings", "background", "driveway", "lawn", "roof", "agent"}


def scene_objects(scene, robot):
    """{name: object} for every object in the scene except structure (walls, floors, ...) and the robot."""
    out = {}
    for obj in scene.objects:
        if obj is robot or str(getattr(obj, "category", "")) in STRUCTURE:
            continue
        out[obj.name] = obj
    return out


class ChainOracle(Memory):
    name = "M5"

    def ask(self, obj, text):
        p = _pose(obj)[0]
        return {"kind": "point", "xy": [float(p[0]), float(p[1])], "z": float(p[2])}


class SceneObjectMap(Memory):
    """M4 for chains: every scene object the head camera sees (in the image and the first thing a ray from the camera
    hits) is stored by name with its category, position, first/last-seen step and view count. A question names a
    category (the C#3 object's), not an instance: the most recently seen object of that category answers."""

    name = "M4"

    def __init__(self, objs, camera):
        self.objs, self.camera = objs, camera
        self.nodes, self.writes, self.write_s, self.hit = {}, 0, 0.0, None

    def write(self, step, cam):
        t0 = time.time()
        self.writes += 1
        for name, obj in self.objs.items():
            try:
                p = _pose(obj)[0]
                if not self.camera.in_image(p, cam) or not self.camera.visible(obj, cam):
                    continue
                node = self.nodes.setdefault(name, {"category": str(obj.category), "first_seen": step, "views": 0})
                node.update(pos=[round(float(v), 3) for v in p], last_seen=step, views=node["views"] + 1)
            except Exception as e:
                LIVE.last_error = f"M4 write {name}: {e!r}"
        self.write_s += time.time() - t0

    def _find(self, obj):
        cat = str(obj.category)
        cands = [(n["last_seen"], n["views"], k) for k, n in self.nodes.items() if n["category"] == cat]
        if not cands:
            return None, cat
        self.hit = max(cands)[2]
        return self.nodes[self.hit], cat

    def ask(self, obj, text):
        node, _ = self._find(obj)
        if node is None:
            return None
        return {"kind": "point", "xy": node["pos"][:2], "z": node["pos"][2], "object": self.hit}

    def stats(self):
        return {"writes": self.writes, "objects_seen": len(self.nodes), "bytes": len(json.dumps(self.nodes)),
                "write_s": round(self.write_s, 2), "hit": self.hit}  # fmt: skip


class RoomMemory(SceneObjectMap):
    """M6: as M4, but the answer is only the room the object was last seen in (and that room's central free spot)."""

    name = "M6"

    def __init__(self, objs, camera, room_of, room_point):
        super().__init__(objs, camera)
        self.room_of, self.room_point = room_of, room_point

    def ask(self, obj, text):
        node, _ = self._find(obj)
        if node is None:
            return None
        room = self.room_of(node["pos"])
        xy = self.room_point(room) if room else None
        if xy is None:
            return None
        return {"kind": "room", "room": room, "xy": xy, "object": self.hit}

    def stats(self):
        rooms = {}
        for n in self.nodes.values():  # what an object -> room memory holds
            rooms.setdefault(n["category"], self.room_of(n["pos"]))
        return {**super().stats(), "bytes": len(json.dumps(rooms))}


class ClipMemory(Memory):
    """M3: picture memory. Every `every` steps it keeps the latest head-camera frame's CLIP embeddings (full image,
    centre and four quadrants, from clip_server.py) with the camera's position and heading. A question is a text
    ("a photo of a poster"); the frame with the best-matching crop answers with where the camera stood and its heading."""

    name = "M3"

    def __init__(self, url="http://127.0.0.1:8610", every=15):
        self.url, self.every = url, int(every)
        self.frames, self.embs, self.last, self.errors, self.write_s, self.best = [], [], -10**9, 0, 0.0, None

    def _post(self, path, data, ctype):
        req = urllib.request.Request(self.url + path, data=data, headers={"Content-Type": ctype})
        with urllib.request.urlopen(req, timeout=10) as r:
            out = json.loads(r.read())
        k, d = int(out["k"]), int(out["d"])
        return np.frombuffer(base64.b64decode(out["emb"]), dtype=np.float16).reshape(k, d)

    def write(self, step, cam):
        if step - self.last < self.every:
            return
        jpg = LIVE.get_frame("head")
        if jpg is None:
            return
        t0 = time.time()
        try:
            emb = self._post("/image", jpg, "image/jpeg")
        except Exception as e:
            self.errors += 1
            LIVE.last_error = f"M3 write: {e!r}"
            return
        cp, cr = cam
        fwd = cr @ np.array([0.0, 0.0, -1.0])  # USD camera looks along -z
        self.frames.append({"step": int(step), "xy": [round(float(cp[0]), 3), round(float(cp[1]), 3)],
                            "yaw": round(math.atan2(fwd[1], fwd[0]), 4)})  # fmt: skip
        self.embs.append(emb)
        self.last = step
        self.write_s += time.time() - t0

    # Fixed before any M3 run: a frame's score for the query is its match with the query minus its mean match with
    # these neutral texts (CLIP rates some frames higher for every text), per crop, best crop.
    NEUTRAL = ("a photo of a room", "a photo of a wall", "a photo of a floor", "a photo of furniture")

    def ask(self, obj, text):
        if not self.frames:
            return None
        t = self._post("/text", json.dumps({"texts": [text, *self.NEUTRAL]}).encode(), "application/json").astype(np.float32)
        sims = np.stack(self.embs).astype(np.float32) @ t.T  # (frames, crops, 1 + neutral)
        scores = sims[..., 0] - sims[..., 1:].mean(axis=-1)  # (frames, crops)
        best = scores.max(axis=1)
        order = np.argsort(-best)
        i = int(order[0])
        f = self.frames[i]
        self.best = {"text": text, "frames": len(self.frames),
                     "top": [{"step": self.frames[j]["step"], "score": round(float(best[j]), 4),
                              "crop": int(np.argmax(scores[j]))} for j in order[:5]]}  # fmt: skip
        return {"kind": "view", "xy": f["xy"], "yaw": f["yaw"], "step": f["step"], "score": round(float(best[i]), 4)}

    def stats(self):
        n = len(self.frames)
        return {"frames": n, "bytes": int(sum(e.nbytes for e in self.embs)) + len(json.dumps(self.frames)),
                "write_s": round(self.write_s, 2), "errors": self.errors, "best": self.best}  # fmt: skip


def make_chain_memory(kind, scene_objs, camera, room_of, room_point, clip_every=15):
    kind = (kind or "M0").upper()
    if kind == "M5":
        return ChainOracle()
    if kind == "M4":
        return SceneObjectMap(scene_objs, camera)
    if kind == "M6":
        return RoomMemory(scene_objs, camera, room_of, room_point)
    if kind == "M3":
        return ClipMemory(os.environ.get("PM_CLIP_URL", "http://127.0.0.1:8610"), every=clip_every)
    return Memory()


class StartController:
    """Runs the scripted part of an episode (start condition, memory hand-over), then gives control to the VLA.

    LivePolicy calls observe() on every query and act() while active(); act() returns an action tensor for a
    scripted step, or None when control passes to the VLA at this very step.
    """

    def __init__(self, robot, objects, camera, mode="default", target=None, look_steps=60, memory="M0",
                 write_every=5, tol_deg=7.0, max_turn_steps=400, scene=None, rooms=None, stop_m=1.0,
                 max_nav_steps=1800, move_target=False, face_with=None, fit_deg=70.0, relocate=None,
                 task=None, chain=None):  # fmt: skip
        self.robot, self.objects, self.camera = robot, objects, camera
        self.chain = dict(chain or {})
        self.relocate = (dict(relocate) if isinstance(relocate, dict) else {}) if relocate else None
        self.task = task
        self.face_with, self.fit = [str(o) for o in (face_with or [])], math.radians(float(fit_deg))
        missing = [o for o in self.face_with if o not in objects]
        if missing:
            raise ValueError(f"face_with {missing} are not task objects; choose from {sorted(objects)}")
        self.scene, self.rooms, self.stop_m, self.max_nav = scene, list(rooms or []), float(stop_m), int(max_nav_steps)
        self.move_target = bool(move_target)  # probe B: the target is moved while the robot faces away
        self.tour, self.tour_i, self.spun, self.last_yaw, self.path, self.points = [], 0, 0.0, None, None, {}
        self.mode, self.target, self.look_steps = mode, target, int(look_steps)
        self.memory = make_memory(memory, objects, camera)
        self.write_every, self.tol, self.max_turn = int(write_every), math.radians(tol_deg), int(max_turn_steps)
        if mode != "default" and target not in objects:
            raise ValueError(f"start target {target!r} is not a task object; choose from {sorted(objects)}")
        self.phase = "init" if mode != "default" else "policy"
        self.handover_step = 0 if mode == "default" else None
        self.events = []
        self.answer = None
        self.n = 0
        self.face_yaw = None
        self.goal = None
        self.stage = None  # chain: "c1" | "c2" | "c3"
        self.marks = {}  # chain: step of each part's start / grasp / hand-over
        self._free_world = None
        if mode == "chain":
            c = self.chain
            if c.get("c2_target") not in objects:
                raise ValueError(f"chain c2_target {c.get('c2_target')!r} is not a task object; choose from {sorted(objects)}")
            if not c.get("c3_prompt"):
                raise ValueError("chain needs c3_prompt (the C#3 command)")
            self.write_every = int(c.get("write_every", 10))
            self.memory = make_chain_memory(memory, scene_objects(scene, robot), camera, self._room_of,
                                            self._room_point, clip_every=int(c.get("clip_every", 10)))  # fmt: skip

    # -- helpers
    def _event(self, step, what, **kw):
        self.events.append({"step": int(step), "event": what, **kw})

    def _robot_xy_yaw(self):
        p, q = _pose(self.robot)
        return p, _yaw(q)

    def _target_pos(self):
        return _pose(self.objects[self.target])[0]

    def _teleport_yaw(self, yaw):
        self.robot.set_position_orientation(orientation=_quat_from_yaw(yaw), frame="scene")

    def _rotate(self, err):
        a = no_op_action(self.robot)
        mag = max(0.3, min(1.0, 2.0 * abs(err)))
        base = self.robot.controller_action_idx["base"].cpu()
        a[base] = th.tensor([0.0, 0.0, math.copysign(mag, err)])
        return a.unsqueeze(0)

    def _hold(self):
        return no_op_action(self.robot).unsqueeze(0)

    def _handover(self, step):
        self.phase, self.handover_step = "policy", int(step)
        self._event(step, "handover")
        return None

    # -- called by LivePolicy
    def active(self):
        return self.phase != "policy"

    def observe(self, step):
        if self.mode == "chain":
            every = self.write_every  # the same rate in every part, scripted or Comet
        else:
            every = self.write_every if self.active() else 2 * self.write_every
        if isinstance(self.memory, Memory) and type(self.memory) is not Memory and step % every == 0:
            try:
                self.memory.write(step, self.camera.pose())
            except Exception as e:
                LIVE.last_error = f"memory write: {e!r}"
        if self.mode == "chain" and self.phase == "policy":
            self._chain_watch(step)

    def act(self, step):
        pos, yaw = self._robot_xy_yaw()
        if self.mode == "chain":
            return self._chain(step, pos, yaw)
        if self.mode == "tour" and self.phase in ("init", "tour_go", "tour_spin", "relocate", "query", "navigate"):
            return self._tour(step, pos, yaw)
        if self.phase == "init":
            if self.relocate is not None:
                self._relocate(step, pos)
            t = self._target_pos()
            self.face_yaw = math.atan2(t[1] - pos[1], t[0] - pos[0])
            if self.face_with and self.mode in ("face", "look_away"):
                offs = [0.0] + [
                    _wrap(math.atan2(float(p[1] - pos[1]), float(p[0] - pos[0])) - self.face_yaw)
                    for p in (_pose(self.objects[o])[0] for o in self.face_with)
                ]
                spread = max(offs) - min(offs)
                fits = spread <= self.fit
                if fits:
                    self.face_yaw = _wrap(self.face_yaw + (max(offs) + min(offs)) / 2)
                self._event(step, "face_with", objects=self.face_with, spread_deg=round(math.degrees(spread), 1),
                            fits=bool(fits))  # fmt: skip
            start_yaw = self.face_yaw + (math.pi if self.mode == "away" else 0.0)
            self._teleport_yaw(start_yaw)
            self._event(step, "teleport", yaw_deg=round(math.degrees(_wrap(start_yaw)), 1))
            self.phase = "look" if self.mode == "look_away" else "handover_next"
            return self._hold()  # this observation predates the teleport
        if self.phase == "handover_next":
            return self._handover(step)
        if self.phase == "look":
            self.n += 1
            if self.n >= self.look_steps:
                self.goal, self.n = _wrap(self.face_yaw + math.pi), 0
                self.phase = "turn"
                self._event(step, "turn_away")
            return self._hold()
        if self.phase == "turn":
            self.n += 1
            err = _wrap(self.goal - yaw)
            if abs(err) > self.tol and self.n < self.max_turn:
                return self._rotate(err)
            self._event(step, "turned", err_deg=round(math.degrees(err), 1), steps=self.n)
            if self.move_target:
                self._move_target(step)
            return self._query_and_recover(step)
        if self.phase == "recover":
            self.n += 1
            err = _wrap(math.atan2(self.answer[1] - pos[1], self.answer[0] - pos[0]) - yaw)
            if abs(err) > self.tol and self.n < self.max_turn:
                return self._rotate(err)
            self._event(step, "recovered", err_deg=round(math.degrees(err), 1), steps=self.n)
            return self._handover(step)
        return self._handover(step)

    # -- V3 / Step 6: tour the house, start elsewhere, navigate with the memory's answer
    def _teleport(self, xy, yaw):
        p, _ = _pose(self.robot)
        self.robot.set_position_orientation(
            position=th.tensor([xy[0], xy[1], p[2]], dtype=th.float32), orientation=_quat_from_yaw(yaw), frame="scene"
        )

    def _room_of(self, xy):
        try:
            return self.scene.seg_map.get_room_instance_by_point(th.tensor(list(xy[:2]), dtype=th.float32))
        except Exception:
            return None

    def _tour(self, step, pos, yaw):
        if self.phase == "init":
            self.points = room_points(self.scene, self.robot, self.rooms)
            here = self._room_of(pos)
            self.tour = sorted(self.points, key=lambda r: (r != here, r))
            self._event(step, "tour_plan", rooms=self.tour, points=self.points)
            if not self.tour:
                return self._handover(step)
            self.phase, self.tour_i = "tour_go", 0
        if self.phase == "tour_go":
            room = self.tour[self.tour_i]
            self._teleport(self.points[room], 0.0)
            self._event(step, "tour_room", room=room)
            self.phase, self.spun, self.last_yaw, self.n = "tour_spin", 0.0, None, 0
            return self._hold()
        if self.phase == "tour_spin":
            if self.last_yaw is not None:
                self.spun += abs(_wrap(yaw - self.last_yaw))
            self.last_yaw, self.n = yaw, self.n + 1
            if self.spun < 2 * math.pi - 0.15 and self.n < 500:
                return self._rotate(1.0)
            self.tour_i += 1
            self.phase = "tour_go" if self.tour_i < len(self.tour) else "relocate"
            return self._hold()
        if self.phase == "relocate":
            t = self._target_pos()
            t_room = self._room_of(t)
            options = [r for r in self.points if r != t_room] or list(self.points)
            room = max(options, key=lambda r: math.hypot(self.points[r][0] - t[0], self.points[r][1] - t[1]))
            xy = self.points[room]
            away = math.atan2(t[1] - xy[1], t[0] - xy[0]) + math.pi
            self._teleport(xy, away)
            self._event(step, "start_room", room=room, target_room=t_room, xy=xy,
                        yaw_deg=round(math.degrees(_wrap(away)), 1))  # fmt: skip
            self.phase = "query"
            return self._hold()
        if self.phase == "query":
            self.answer = self.memory.query(self.target)
            truth = self._target_pos()
            err = None if self.answer is None else float(np.linalg.norm(np.asarray(self.answer)[:2] - truth[:2]))
            self._event(step, "memory_query", memory=self.memory.name, answer=self.answer,
                        error_m=None if err is None else round(err, 3))  # fmt: skip
            if self.answer is None:
                return self._handover(step)
            src = nearest_free(self.scene, self.robot, pos[:2])
            goal = nearest_free(self.scene, self.robot, self.answer[:2])
            path, dist = (None, None) if src is None or goal is None else self.scene.trav_map.get_shortest_path(
                0, th.tensor(src, dtype=th.float32), th.tensor(goal, dtype=th.float32), entire_path=True,
                robot=self.robot,
            )  # fmt: skip
            if path is None:
                self._event(step, "no_path", src=src, goal=goal)
                return self._handover(step)
            self.goal_free = goal
            self.path = [[float(v) for v in w] for w in path.cpu()]
            self._event(step, "path", waypoints=len(self.path), geodesic_m=round(float(dist), 2))
            self.phase, self.n = "navigate", 0
        if self.phase == "navigate":
            self.n += 1
            gx, gy = self.answer[0], self.answer[1]
            fx, fy = self.goal_free
            at_end = len(self.path) <= 1 and math.hypot(fx - pos[0], fy - pos[1]) < 0.3
            if math.hypot(gx - pos[0], gy - pos[1]) <= self.stop_m or at_end or self.n > self.max_nav or not self.path:
                self._event(step, "arrived", dist_m=round(math.hypot(gx - pos[0], gy - pos[1]), 2), steps=self.n)
                self.phase, self.n = "recover", 0
                return self.act(step)
            while len(self.path) > 1 and math.hypot(self.path[0][0] - pos[0], self.path[0][1] - pos[1]) < 0.4:
                self.path.pop(0)
            wx, wy = self.path[0]
            dx, dy = wx - pos[0], wy - pos[1]
            c, sn = math.cos(yaw), math.sin(yaw)
            lx, ly = c * dx + sn * dy, -sn * dx + c * dy
            d = math.hypot(lx, ly) or 1e-6
            speed = min(0.5, d) / 0.75  # command units: output velocity = 0.75 m/s x command
            a = no_op_action(self.robot)
            base = self.robot.controller_action_idx["base"].cpu()
            wz = max(-1.0, min(1.0, 1.5 * _wrap(math.atan2(dy, dx) - yaw)))
            a[base] = th.tensor([speed * lx / d, speed * ly / d, wz], dtype=th.float32)
            return a.unsqueeze(0)
        return self._handover(step)

    # -- chain (point 3)
    def _cell_room_ids(self, world):
        """Room-instance id at each [x, y] row. Indexed by hand: OmniGibson's world_to_map flips every dimension of a
        batch, which also reverses the order of the points (found 20 Nov; point 2's room filter was inactive because of
        it, though all 14 of its relocations still landed in loaded rooms - checked)."""
        seg = self.scene.seg_map
        res, size = float(seg.map_resolution), float(seg.map_size)
        rim = seg.room_ins_map.cpu().numpy()
        i = np.clip((world[:, 1] / res + size / 2.0).astype(int), 0, rim.shape[0] - 1)
        j = np.clip((world[:, 0] / res + size / 2.0).astype(int), 0, rim.shape[1] - 1)
        return rim[i, j]

    def _free(self):
        """World [x, y] of every free cell of the traversability map, eroded by the robot's size (cached)."""
        if self._free_world is None:
            trav = self.scene.trav_map
            free = trav._erode_trav_map(th.clone(trav.floor_map[0]), robot=self.robot)
            cells = th.stack(th.where(free > 0), dim=1)
            self._free_world = trav.map_to_world(cells.float()).cpu().numpy().astype(np.float64)
        return self._free_world

    def _near_free(self, xy):
        w = self._free()
        i = int(np.argmin(np.hypot(w[:, 0] - float(xy[0]), w[:, 1] - float(xy[1]))))
        return [float(w[i, 0]), float(w[i, 1])]

    def _clear(self, x0, y0, x1, y1):
        """Floor line of sight (furniture is not free floor; the unseen ends are skipped)."""
        trav = self.scene.trav_map
        floor = trav.floor_map[0]
        for s in np.linspace(0.0, 1.0, 40)[3:-3]:
            c = trav.world_to_map(th.tensor([x0 + s * (x1 - x0), y0 + s * (y1 - y0)], dtype=th.float32))
            i, j = int(c[0]), int(c[1])
            if not (0 <= i < floor.shape[0] and 0 <= j < floor.shape[1]) or float(floor[i, j]) <= 0:
                return False
        return True

    def _room_point(self, room):
        if room not in self.points:
            self.points.update(room_points(self.scene, self.robot, [room]))
        return self.points.get(room)

    def _plan(self, step, pos, goal_xy, tag, max_detour=None):
        src, goal = self._near_free(pos[:2]), self._near_free(goal_xy)
        path, dist = self.scene.trav_map.get_shortest_path(
            0, th.tensor(src, dtype=th.float32), th.tensor(goal, dtype=th.float32), entire_path=True, robot=self.robot
        )
        if path is None:
            self._event(step, "no_path", leg=tag, src=src, goal=goal)
            return False
        straight = math.hypot(goal[0] - src[0], goal[1] - src[1])
        if max_detour is not None and float(dist) > max_detour * straight + 3.0:  # e.g. out through a garden door
            self._event(step, "path_detour", leg=tag, geodesic_m=round(float(dist), 2), straight_m=round(straight, 2))
            return False
        self.goal_free = goal
        self.path = [[float(v) for v in w] for w in path.cpu()]
        self.n = 0
        self._event(step, "path", leg=tag, waypoints=len(self.path), geodesic_m=round(float(dist), 2))
        return True

    def _drive(self, pos, yaw, goal_xy, stop_m):
        """One path-following step towards goal_xy (holonomic base velocities); None once there."""
        self.n += 1
        gx, gy = goal_xy
        fx, fy = self.goal_free
        at_end = len(self.path) <= 1 and math.hypot(fx - pos[0], fy - pos[1]) < 0.3
        if math.hypot(gx - pos[0], gy - pos[1]) <= stop_m or at_end or self.n > self.max_nav or not self.path:
            return None
        while len(self.path) > 1 and math.hypot(self.path[0][0] - pos[0], self.path[0][1] - pos[1]) < 0.4:
            self.path.pop(0)
        wx, wy = self.path[0]
        dx, dy = wx - pos[0], wy - pos[1]
        c, sn = math.cos(yaw), math.sin(yaw)
        lx, ly = c * dx + sn * dy, -sn * dx + c * dy
        d = math.hypot(lx, ly) or 1e-6
        speed = min(0.5, d) / 0.75  # command units: output velocity = 0.75 m/s x command
        a = no_op_action(self.robot)
        base = self.robot.controller_action_idx["base"].cpu()
        wz = max(-1.0, min(1.0, 1.5 * _wrap(math.atan2(dy, dx) - yaw)))
        a[base] = th.tensor([speed * lx / d, speed * ly / d, wz], dtype=th.float32)
        return a.unsqueeze(0)

    def _turn(self, yaw, goal_yaw):
        """One rotate-in-place step towards goal_yaw; None once within tolerance (or after max_turn steps)."""
        self.n += 1
        err = _wrap(goal_yaw - yaw)
        if abs(err) > self.tol and self.n < self.max_turn:
            return self._rotate(err)
        return None

    def _yaw_to(self, pos, xy):
        return math.atan2(float(xy[1]) - pos[1], float(xy[0]) - pos[0])

    def _chain(self, step, pos, yaw):
        c = self.chain
        if self.phase == "init":
            self.stage = "c1"
            self.home = [float(pos[0]), float(pos[1])]
            self.marks["c1_start"] = int(step)
            if not self._relocate_chain(step, pos):
                return self._chain_c2(step)  # no spot or no route: C#2/C#3 without a C#1 sighting (the run is flagged)
            self.phase = "c1_go"
            return self._hold()
        if self.phase == "c1_go":
            a = self._drive(pos, yaw, self.pass_xy, 0.25)
            if a is not None:
                return a
            self._event(step, "c1_arrived", dist_to_target_m=round(math.hypot(*(self._target_pos()[:2] - pos[:2])), 2),
                        steps=self.n)  # fmt: skip
            self.phase, self.n = "c1_face", 0
        if self.phase == "c1_face":
            a = self._turn(yaw, self._yaw_to(pos, self._target_pos()))
            if a is not None:
                return a
            self.phase, self.n, self.c1_seen = "c1_look", 0, 0
        if self.phase == "c1_look":
            self.n += 1
            if self.camera.visible(self.objects[self.target]):
                self.c1_seen += 1
            if self.n < self.look_steps:
                return self._hold()
            self._event(step, "c1_looked", steps=self.n, visible_steps=self.c1_seen)
            if not self._plan(step, pos, self.home, "c1_back"):
                return self._chain_c2(step)
            self.phase = "c1_back"
        if self.phase == "c1_back":
            a = self._drive(pos, yaw, self.home, 0.3)
            if a is not None:
                return a
            self._event(step, "c1_home", dist_m=round(math.hypot(self.home[0] - pos[0], self.home[1] - pos[1]), 2))
            self.phase, self.n = "c1_face2", 0
        if self.phase == "c1_face2":
            a = self._turn(yaw, self._yaw_to(pos, _pose(self.objects[c["c2_target"]])[0]))
            if a is not None:
                return a
            return self._chain_c2(step)
        if self.phase == "c3_init":
            return self._chain_c3(step, pos, yaw)
        if self.phase in ("c3_nav", "c3_face"):
            ans = self.answer
            if self.phase == "c3_nav":
                stop = 1.0 if ans["kind"] == "point" else 0.3
                a = self._drive(pos, yaw, ans["xy"], stop)
                if a is not None:
                    return a
                self._event(step, "c3_arrived", steps=self.n,
                            dist_to_answer_m=round(math.hypot(ans["xy"][0] - pos[0], ans["xy"][1] - pos[1]), 2))  # fmt: skip
                self.phase, self.n = "c3_face", 0
            if ans["kind"] == "point":
                a = self._turn(yaw, self._yaw_to(pos, ans["xy"]))
            elif ans["kind"] == "view":
                a = self._turn(yaw, ans["yaw"])
            else:
                a = None
            if a is not None:
                return a
            return self._chain_handover_c3(step)
        return self._handover(step)

    def _chain_c2(self, step):
        self.stage = "c2"
        self.marks["c2_start"] = int(step)
        self._event(step, "c2_start", prompt=LIVE.prompt)
        return self._handover(step)

    def _chain_watch(self, step):
        """While Comet drives: end C#2 at its grasp (+ hold) or time limit; end the episode when C#3's time is up."""
        c = self.chain
        if self.stage == "c2":
            if "c2_grasp" not in self.marks:
                c2 = self.objects[c["c2_target"]]
                held = [a for a, o in (getattr(self.robot, "_ag_obj_in_hand", None) or {}).items() if o is c2]
                if held:
                    self.marks["c2_grasp"] = int(step)
                    self._event(step, "c2_grasp", arms=held)
            elapsed = step - self.marks["c2_start"]
            grasp_done = "c2_grasp" in self.marks and step - self.marks["c2_grasp"] >= int(c.get("c2_hold_steps", 30))
            if grasp_done or elapsed >= int(c.get("c2_max_steps", 1350)):
                self._event(step, "c2_end", reason="grasp" if grasp_done else "time", steps=elapsed)
                self.phase = "c3_init"
        elif self.stage == "c3" and "c3_start" in self.marks:
            if step - self.marks["c3_start"] >= int(c.get("c3_steps", 2700)) and not LIVE.stop_requested:
                self._event(step, "chain_end")
                LIVE.stop_reason, LIVE.stop_requested = "chain_end", True

    def _chain_c3(self, step, pos, yaw):
        c = self.chain
        self.stage = "c3"
        self.marks["c3_start"] = int(step)
        released = []
        for arm in getattr(self.robot, "arm_names", []):
            try:
                if (getattr(self.robot, "_ag_obj_in_hand", None) or {}).get(arm) is not None:
                    released.append(arm)
                    self.robot.release_grasp_immediately(arm=arm)
            except Exception as e:
                LIVE.last_error = f"release ({arm}): {e!r}"
        LIVE.set_prompt(c["c3_prompt"])
        target = self.objects[self.target]
        truth = self._target_pos()
        self._event(step, "c3_start", released=released, prompt=c["c3_prompt"],
                    target_visible=bool(self.camera.visible(target)),
                    target_dist_m=round(math.hypot(truth[0] - pos[0], truth[1] - pos[1]), 2))  # fmt: skip
        t0 = time.time()
        try:
            self.answer = self.memory.ask(target, c.get("c3_query") or f"a photo of a {target.category}") \
                if hasattr(self.memory, "ask") else None  # fmt: skip
        except Exception as e:
            self.answer = None
            LIVE.last_error = f"memory ask: {e!r}"
        err = None if self.answer is None else math.hypot(self.answer["xy"][0] - truth[0], self.answer["xy"][1] - truth[1])
        self._event(step, "memory_query", memory=self.memory.name, answer=self.answer, query_s=round(time.time() - t0, 3),
                    error_m=None if err is None else round(err, 3))  # fmt: skip
        if self.answer is None or not self._plan(step, pos, self.answer["xy"], "c3_nav"):
            return self._chain_handover_c3(step)
        self.phase = "c3_nav"
        return self._chain(step, pos, yaw)

    def _chain_handover_c3(self, step):
        self.marks["c3_handover"] = int(step)
        self._event(step, "c3_handover")
        self.phase = "policy"
        return None

    def _relocate_chain(self, step, pos):
        """Put the C#3 object on free floor where it never was in training, out of sight of the C#2 area, and pick the
        C#1 pass point (free floor 1.5-2.5 m from it with a clear floor view, reachable from the start)."""
        cfg, c = self.relocate or {}, self.chain
        min_train, min_home = float(cfg.get("min_train_m", 2.0)), float(cfg.get("min_home_m", 3.0))
        p_lo, p_hi = (float(v) for v in cfg.get("pass_m", [1.5, 2.5]))
        train_task = cfg.get("train_task") or self.task
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "placements.json")) as f:
            train = np.asarray(json.load(f)[train_task][self.target]["xy"], dtype=np.float64)
        obj, old = self.objects[self.target], self._target_pos()
        world = self._free()
        hx, hy = self.home
        c2p = _pose(self.objects[c["c2_target"]])[0]
        room = cfg.get("room") or self._room_of(old)
        seg = self.scene.seg_map
        name_to_id = seg.room_ins_name_to_ins_id
        room_id = self._cell_room_ids(world)
        # Rooms in order of preference: the object's usual room first (the C#3 command names it), then cfg "rooms"
        rooms = [room] + [r for r in cfg.get("rooms", []) if r != room]
        pref = np.full(len(world), 99)
        for k, r in enumerate(rooms):
            if r in name_to_id:
                pref[(room_id == name_to_id[r]) & (pref == 99)] = k
        keep = pref < 99
        # The C#1 pass point stays indoors (the garden doors may be shut), unless the object's room is the garden
        pass_rooms = cfg.get("pass_rooms") or [r for r in self.rooms if not r.startswith("garden")] or list(self.rooms)
        pass_ok = np.isin(room_id, [name_to_id[r] for r in pass_rooms if r in name_to_id])
        if room.startswith("garden"):
            pass_ok |= room_id == name_to_id.get(room, -1)
        detour = float(cfg.get("max_detour", 2.5))
        keep &= np.hypot(world[:, 0] - hx, world[:, 1] - hy) >= min_home
        keep &= np.hypot(world[:, 0] - float(c2p[0]), world[:, 1] - float(c2p[1])) >= min_home
        for name, o in self.objects.items():
            if name != self.target and "floor" not in name:
                p = _pose(o)[0]
                keep &= np.hypot(world[:, 0] - float(p[0]), world[:, 1] - float(p[1])) >= 1.0
        d_train = np.full(len(world), -1.0)
        idx = np.where(keep)[0]
        for k in range(0, len(idx), 4096):
            part = idx[k:k + 4096]
            d_train[part] = np.min(np.linalg.norm(world[part, None, :] - train[None, :, :], axis=2), axis=1)
        tried = []
        for used in (min_train, min_train / 2):
            cand = [i for i in np.where(keep & (d_train >= used))[0]]
            hidden = {i: not self._clear(hx, hy, world[i, 0], world[i, 1])
                      and not self._clear(float(c2p[0]), float(c2p[1]), world[i, 0], world[i, 1]) for i in cand}  # fmt: skip
            # Preferred room, hidden spots first, then the nearest to the C#2 area (the fairest case for no memory: a
            # short search)
            cand.sort(key=lambda i: (pref[i], not hidden[i], math.hypot(world[i, 0] - hx, world[i, 1] - hy)))
            tried.append({"min_train_m": used, "candidates": len(cand), "hidden": int(sum(hidden.values()))})
            for i in cand[:60]:
                x, y = float(world[i, 0]), float(world[i, 1])
                r = np.hypot(world[:, 0] - x, world[:, 1] - y)
                ring = [j for j in np.where((r >= p_lo) & (r <= p_hi) & pass_ok)[0]]
                ring.sort(key=lambda j: math.hypot(world[j, 0] - hx, world[j, 1] - hy))
                pas = next((j for j in ring[:80] if self._clear(world[j, 0], world[j, 1], x, y)), None)
                if pas is None:
                    continue
                self.pass_xy = [float(world[pas, 0]), float(world[pas, 1])]
                if not self._plan(step, pos, self.pass_xy, "c1_go", max_detour=detour):
                    continue
                lo_z = float(obj.aabb[0][2]) if hasattr(obj, "aabb") else float(old[2])
                z = float(pos[2]) + (float(old[2]) - lo_z) + 0.01
                obj.set_position_orientation(position=th.tensor([x, y, z], dtype=th.float32), frame="scene")
                try:
                    obj.keep_still()
                except Exception:
                    pass
                self._event(step, "relocated", old=[round(float(v), 3) for v in old], new=[round(x, 3), round(y, 3), round(z, 3)],
                            moved_m=round(math.hypot(x - float(old[0]), y - float(old[1])), 2), room=self._room_of([x, y]),
                            usual_room=room, pass_room=self._room_of(self.pass_xy),
                            nearest_training_m=round(float(d_train[i]), 2), min_train_used_m=used,
                            hidden_from_c2=bool(hidden[i]), home_dist_m=round(math.hypot(x - hx, y - hy), 2),
                            pass_xy=[round(v, 3) for v in self.pass_xy], tried=tried)  # fmt: skip
                return True
        self._event(step, "relocate_failed", tried=tried, room=room)
        return False

    def _move_target(self, step):
        """Probe B: put the target on the floor at the robot's side (same distance, +90 deg from where it was), out of
        view, while the robot faces away. A memory that is not updated (M4 without a new sighting) answers the old spot;
        the oracle answers the new one."""
        p, _ = _pose(self.robot)
        t = self._target_pos()
        ang = math.atan2(t[1] - p[1], t[0] - p[0]) + math.pi / 2
        d = math.hypot(t[0] - p[0], t[1] - p[1])
        want = [p[0] + d * math.cos(ang), p[1] + d * math.sin(ang)]
        xy = (nearest_free(self.scene, self.robot, want) if self.scene is not None else None) or want
        new = th.tensor([xy[0], xy[1], float(p[2]) + 0.15], dtype=th.float32)
        obj = self.objects[self.target]
        obj.set_position_orientation(position=new, frame="scene")
        try:
            obj.keep_still()
        except Exception:
            pass
        self._event(step, "moved_target", old=[round(float(v), 3) for v in t], new=[round(float(v), 3) for v in new.tolist()],
                    moved_m=round(math.hypot(xy[0] - t[0], xy[1] - t[1]), 2))  # fmt: skip

    def _relocate(self, step, pos):
        """Put the target on free floor where it never was in training (see the module docstring)."""
        cfg = self.relocate
        min_train, lo, hi = (float(cfg.get("min_train_m", 2.0)), float(cfg.get("min_robot_m", 1.5)),
                             float(cfg.get("max_robot_m", 4.0)))  # fmt: skip
        with open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "placements.json")) as f:
            train = np.asarray(json.load(f)[self.task][self.target]["xy"], dtype=np.float64)
        obj, old = self.objects[self.target], self._target_pos()
        rx, ry = float(pos[0]), float(pos[1])
        want = min(max(math.hypot(float(old[0]) - rx, float(old[1]) - ry), lo), hi)
        trav, seg = self.scene.trav_map, self.scene.seg_map
        floor = trav.floor_map[0]
        free = trav._erode_trav_map(th.clone(floor), robot=self.robot)
        cells = th.stack(th.where(free > 0), dim=1)
        world = trav.map_to_world(cells.float()).cpu().numpy().astype(np.float64)
        keep = np.ones(len(world), dtype=bool)
        ids = [seg.room_ins_name_to_ins_id[r] for r in self.rooms if r in seg.room_ins_name_to_ins_id]
        if ids:  # only the loaded rooms (indexed by hand, see _cell_room_ids)
            keep &= np.isin(self._cell_room_ids(world), ids)
        r = np.hypot(world[:, 0] - rx, world[:, 1] - ry)
        keep &= (r >= lo) & (r <= hi)
        d_train = np.full(len(world), -1.0)
        idx = np.where(keep)[0]  # only the cells already in range (a full N x 300 matrix would be ~1 GB)
        for k in range(0, len(idx), 4096):
            part = idx[k:k + 4096]
            d_train[part] = np.min(np.linalg.norm(world[part, None, :] - train[None, :, :], axis=2), axis=1)
        for name, o in self.objects.items():
            if name != self.target and "floor" not in name:
                p = _pose(o)[0]
                keep &= np.hypot(world[:, 0] - float(p[0]), world[:, 1] - float(p[1])) >= 1.0
        def clear(x, y):  # floor line of sight from the robot (furniture is not free floor)
            for s in np.linspace(0.0, 1.0, 40)[3:]:
                c = trav.world_to_map(th.tensor([rx + s * (x - rx), ry + s * (y - ry)], dtype=th.float32))
                i, j = int(c[0]), int(c[1])
                if not (0 <= i < floor.shape[0] and 0 <= j < floor.shape[1]) or float(floor[i, j]) <= 0:
                    return False
            return True

        # Nearest-to-wanted-distance cell with a clear view, min_train_m from every training place; if there is none
        # (the garden: training covers nearly all of it; a small bedroom: the far cells are behind furniture), halve
        # the margin once, and say so (min_train_used_m).
        pick, tried = None, []
        for used in (min_train, min_train / 2):
            order = [i for i in np.argsort(np.abs(r - want)) if keep[i] and d_train[i] >= used]
            pick = next((i for i in order[:400] if clear(world[i, 0], world[i, 1])), None)
            tried.append({"min_train_m": used, "candidates": len(order)})
            if pick is not None:
                break
        if pick is None:
            self._event(step, "relocate_failed", tried=tried, free_cells=len(world), in_range=int(keep.sum()))
            return
        x, y = float(world[pick, 0]), float(world[pick, 1])
        lo_z = float(obj.aabb[0][2]) if hasattr(obj, "aabb") else float(old[2])
        z = float(pos[2]) + (float(old[2]) - lo_z) + 0.01  # object's own origin height above its lowest point
        obj.set_position_orientation(position=th.tensor([x, y, z], dtype=th.float32), frame="scene")
        try:
            obj.keep_still()
        except Exception:
            pass
        self._event(step, "relocated", old=[round(float(v), 3) for v in old], new=[round(x, 3), round(y, 3), round(z, 3)],
                    moved_m=round(math.hypot(x - float(old[0]), y - float(old[1])), 2),
                    robot_dist_m=round(float(r[pick]), 2), wanted_robot_dist_m=round(want, 2),
                    nearest_training_m=round(float(d_train[pick]), 2), min_train_used_m=used,
                    candidates=len(order), tried=tried)  # fmt: skip

    def _query_and_recover(self, step):
        self.answer = self.memory.query(self.target)
        truth = self._target_pos()
        err = None if self.answer is None else float(np.linalg.norm(np.asarray(self.answer)[:2] - truth[:2]))
        self._event(step, "memory_query", memory=self.memory.name, answer=self.answer,
                    error_m=None if err is None else round(err, 3))  # fmt: skip
        if self.answer is None:
            return self._handover(step)
        self.phase, self.n = "recover", 0
        return self.act(step)

    def summary(self):
        return {
            "mode": self.mode,
            "target": self.target,
            "face_with": self.face_with,
            "relocate": self.relocate,
            "look_steps": self.look_steps,
            "memory": self.memory.name,
            "handover_step": self.handover_step,
            "answer": self.answer,
            "events": self.events,
            "memory_stats": self.memory.stats(),
            **({"chain": self.chain, "stage": self.stage, "marks": self.marks, "home": getattr(self, "home", None),
                "pass_xy": getattr(self, "pass_xy", None)} if self.mode == "chain" else {}),  # fmt: skip
        }
