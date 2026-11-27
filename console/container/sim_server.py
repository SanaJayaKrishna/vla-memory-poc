"""PM console sim server: one BEHAVIOR task kept loaded, driven over a small HTTP API.

Runs inside the container in the `behavior6` env:

    python /workspace/code/poc/console/sim_server.py --task-name turning_on_radio --instance-index 0

The environment is built exactly like ``python -m omnigibson.eval.eval`` builds it (same
BatchedEvaluator, robot config, DefaultWrapper, public_test split, seed and timeout), and every episode
runs through ``BatchedEvaluator.run()``, so success, q_score and the result JSON follow the official
evaluator. The only change is the policy class (pm_live.LivePolicy), which adds live frames, a
command that can change during an episode, and a Stop button.

HTTP API (default port 8600, bound to 127.0.0.1):
    GET  /status                 JSON state, step, prompt, last run
    GET  /frame/<name>.jpg       latest frame: follow | head | left_wrist | right_wrist
    POST /run      {"prompt": str, "label": str, "video": bool}
    POST /prompt   {"prompt": str}             change the command during an episode
    POST /stop                                 end the running episode (recorded as a failure)
    POST /camera   {"mode": "follow"|"overhead", "distance": m, "height": m}   third-person camera
    POST /preview                              load the task instance again and refresh the frames
    POST /shutdown                             close the simulator
"""

import argparse
import json
import os
import queue
import sys
import threading
import time
import traceback
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

COMMANDS = queue.Queue()
FRAME_NAMES = ("follow", "head", "left_wrist", "right_wrist")


def parse_args():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--task-name", required=True)
    p.add_argument("--instance-index", type=int, default=0, help="Index into the --mode split (public_test: 0-19).")
    p.add_argument("--mode", choices=("train", "public_test", "hidden_test"), default="public_test")
    p.add_argument("--policy-host", default="127.0.0.1")
    p.add_argument("--policy-port", type=int, default=8000)
    p.add_argument("--http-host", default="127.0.0.1")
    p.add_argument("--http-port", type=int, default=8600)
    p.add_argument("--max-steps", type=int, default=None, help="Episode timeout. Default: 1.5x human demos.")
    p.add_argument("--robot-config", default=None)
    p.add_argument("--env-wrapper", default="omnigibson.eval.wrappers.DefaultWrapper")
    p.add_argument("--output-root", default="/workspace/outputs/console/runs")
    p.add_argument("--viewer-size", default="960x540", help="Follow-camera resolution WxH.")
    p.add_argument("--policy-label", default="", help="Free text stored with each run (e.g. checkpoint name).")
    p.add_argument(
        "--full-scene",
        action="store_true",
        help="Load every room of the house. Default (like the official evaluator): only the task's rooms.",
    )
    p.add_argument(
        "--extra-json",
        default="",
        help='Point 3 chains: {"objects": [{"from_task": t, "inst": BDDL name, "instance": 301}], "max_steps": N}. '
        "Adds another task's object (same house) to the loaded scene once, before the first episode.",
    )
    return p.parse_args()


TASK_DATA = os.environ.get("PM_TASK_DATA", "/workspace/data/behavior/2026-challenge-task-instances")


def add_extra_objects(scene, specs):
    """Add other tasks' objects to the loaded scene: {BDDL name: object}. The model, scale and category come from that
    task's scene template; the pose from its public-test instance (the chain controller moves it before each run).
    The evaluator snapshots the whole scene before each episode, so the object stays loaded across runs."""
    import omnigibson as og
    import torch as th

    from omnigibson.utils.python_utils import create_object_from_init_info

    out = {}
    model = scene.scene_model
    base = f"{TASK_DATA}/scene_test/public/{model}/json"
    for s in specs or []:
        task, inst, k = s["from_task"], s["inst"], int(s.get("instance", 301))
        with open(f"{base}/{model}_task_{task}_0_0_template-partial_rooms.json") as f:
            tpl = json.load(f)
        name = tpl["metadata"]["task"]["inst_to_name"][inst]
        init = json.loads(json.dumps(tpl["objects_info"]["init_info"][name]))
        init["args"]["name"] = f"pm_{name}"
        obj = create_object_from_init_info(init)
        scene.add_object(obj)
        og.sim.step()  # the new object is initialised at the next step
        with open(f"{base}/{model}_task_{task}_instances/{model}_task_{task}_0_{k}_template-tro_state.json") as f:
            st = json.load(f)[inst]["root_link"]
        obj.set_position_orientation(position=th.tensor(st["pos"], dtype=th.float32),
                                     orientation=th.tensor(st["ori"], dtype=th.float32), frame="scene")  # fmt: skip
        obj.keep_still()
        out[inst] = obj
        print(f">>> added {inst} ({name}, {init['args'].get('category')}/{init['args'].get('model')}) from {task} "
              f"instance {k} at {st['pos']}", flush=True)  # fmt: skip
    return out


class Handler(BaseHTTPRequestHandler):
    live = None  # set in main()

    def log_message(self, fmt, *args):  # keep the server log readable
        pass

    def _json(self, code, payload):
        body = json.dumps(payload, default=str).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _body(self):
        n = int(self.headers.get("Content-Length") or 0)
        if not n:
            return {}
        try:
            return json.loads(self.rfile.read(n) or b"{}")
        except json.JSONDecodeError:
            return {}

    def do_GET(self):
        live = self.live
        if self.path.startswith("/status"):
            return self._json(200, live.status())
        if self.path.startswith("/frame/"):
            name = self.path.split("/frame/", 1)[1].split("?")[0].removesuffix(".jpg")
            data = live.get_frame(name)
            if data is None:
                self.send_response(404)
                self.end_headers()
                return
            self.send_response(200)
            self.send_header("Content-Type", "image/jpeg")
            self.send_header("Content-Length", str(len(data)))
            self.send_header("Cache-Control", "no-store")
            self.end_headers()
            self.wfile.write(data)
            return
        self._json(404, {"error": "unknown path"})

    def do_POST(self):
        live = self.live
        body = self._body()
        if self.path == "/run":
            if live.state != "idle":
                return self._json(409, {"error": f"sim server is {live.state}"})
            if not (body.get("prompt") or "").strip():
                return self._json(400, {"error": "empty prompt"})
            live.state = "queued"
            COMMANDS.put(("run", body))
            return self._json(200, {"ok": True})
        if self.path == "/prompt":
            live.set_prompt(body.get("prompt", ""))
            return self._json(200, {"ok": True, "prompt": live.prompt})
        if self.path == "/stop":
            if live.state in ("running", "queued"):
                live.stop_requested = True
                live.state = "stopping"
            return self._json(200, {"ok": True})
        if self.path == "/camera":
            cam = dict(live.camera)
            if body.get("mode") in ("follow", "overhead"):
                cam["mode"] = body["mode"]
            for key, lo, hi in (("distance", 0.0, 6.0), ("height", 0.3, 6.0)):
                if key in body:
                    cam[key] = min(max(float(body[key]), lo), hi)
            live.camera = cam
            if live.state == "idle":
                COMMANDS.put(("refresh", {}))
            return self._json(200, {"ok": True, "camera": cam})
        if self.path == "/preview":
            if live.state != "idle":
                return self._json(409, {"error": f"sim server is {live.state}"})
            COMMANDS.put(("preview", body))
            return self._json(200, {"ok": True})
        if self.path == "/shutdown":
            live.stop_requested = True
            COMMANDS.put(("shutdown", body))
            return self._json(200, {"ok": True})
        self._json(404, {"error": "unknown path"})


def main():
    args = parse_args()
    from pm_live import LIVE

    Handler.live = LIVE
    server = ThreadingHTTPServer((args.http_host, args.http_port), Handler)
    threading.Thread(target=server.serve_forever, daemon=True).start()
    print(f">>> sim server HTTP on {args.http_host}:{args.http_port}", flush=True)

    LIVE.state, LIVE.message = "loading", "starting Isaac Sim"
    from omegaconf import OmegaConf

    from omnigibson.macros import gm

    gm.HEADLESS = True
    gm.RENDER_VIEWER_CAMERA = True  # the follow camera is the viewer camera
    w, h = (int(v) for v in args.viewer_size.lower().split("x"))
    gm.DEFAULT_VIEWER_WIDTH, gm.DEFAULT_VIEWER_HEIGHT = w, h

    import omnigibson as og
    from omnigibson.eval.evaluator import BatchedEvaluator, resolve_instance_ids
    from omnigibson.eval.utils.eval_utils import DEFAULT_EVAL_SEED, seed_everything
    from omnigibson.eval.utils.obs_utils import create_video_writer

    from pm_live import FollowCamera, Tracer, capture
    from pm_memory import HeadCamera, StartController

    seed = seed_everything(DEFAULT_EVAL_SEED)
    extra = json.loads(args.extra_json) if args.extra_json else {}
    if not args.max_steps and extra.get("max_steps"):
        args.max_steps = int(extra["max_steps"])
    instance_id = int(resolve_instance_ids(args.task_name, [args.instance_index], mode=args.mode)[0])
    robot_config = OmegaConf.load(args.robot_config) if args.robot_config else None
    cfg = OmegaConf.create(
        {
            "env_wrapper": {"_target_": args.env_wrapper},
            "policy_name": "websocket",
            "model": {
                "_target_": "pm_live.LivePolicy",
                "host": args.policy_host,
                "port": args.policy_port,
                "scheme": "ws",
                "allow_reconnect": True,
                "action_chunk_size": 0,
            },
            "headless": True,
            "partial_scene_load": not args.full_scene,
            "max_steps": args.max_steps,
            "write_video": True,
            "mode": args.mode,
            "seed": seed,
            "num_envs": 1,
            "task": {"name": args.task_name},
            "robot": robot_config,
        }
    )
    info = {
        "task": args.task_name,
        "mode": args.mode,
        "instance_index": args.instance_index,
        "instance_id": instance_id,
        "policy": f"{args.policy_host}:{args.policy_port}",
        "policy_label": args.policy_label,
        "full_scene": bool(args.full_scene),
        "extra": extra,
    }
    LIVE.info = info
    LIVE.follow_size = (w, h)
    LIVE.message = f"loading {args.task_name} instance {instance_id} (several minutes)"
    print(f">>> loading {info}", flush=True)

    with BatchedEvaluator(cfg) as ev:
        LIVE.camera_keys = dict(ev.robot_camera_names)
        LIVE.max_steps = ev.max_steps
        robot = ev.instance_eval_states[0].env_accessor.robot
        LIVE.follow = FollowCamera(robot, og.sim.viewer_camera)
        head_key = ev.robot_camera_names.get("head", "")
        head_sensor = robot.sensors.get(head_key.split("::", 1)[-1]) if head_key else None
        EXTRA, CLEAN = {}, {}
        if extra.get("objects"):
            EXTRA = add_extra_objects(ev.instance_eval_states[0].env_accessor.scene, extra["objects"])

        def make_tracer():
            accessor = ev.instance_eval_states[0].env_accessor
            return Tracer(accessor.robot, accessor.scene, accessor.object_scope, head_sensor, extra=EXTRA)

        def make_start(spec):
            def factory():
                accessor = ev.instance_eval_states[0].env_accessor
                objects = Tracer(accessor.robot, accessor.scene, accessor.object_scope, head_sensor, extra=EXTRA).objects
                if args.full_scene:
                    rooms = sorted(accessor.scene.seg_map.room_ins_name_to_ins_id)
                else:
                    from omnigibson.eval.utils.eval_utils import TASK_NAMES_TO_ROOMS

                    rooms = TASK_NAMES_TO_ROOMS.get(args.task_name, [])
                return StartController(
                    accessor.robot, objects, HeadCamera(head_sensor, accessor.robot),
                    mode=spec.get("mode", "default"), target=spec.get("target"),
                    look_steps=int(spec.get("look_steps", 60)), memory=spec.get("memory", "M0"),
                    move_target=bool(spec.get("move_target", False)),
                    face_with=spec.get("face_with"), fit_deg=float(spec.get("fit_deg", 70.0)),
                    relocate=spec.get("relocate"), task=args.task_name,
                    scene=accessor.scene, rooms=rooms, chain=spec.get("chain"),
                )  # fmt: skip

            return factory

        try:  # task objects, so a client can choose a start target
            accessor = ev.instance_eval_states[0].env_accessor
            LIVE.info["task_objects"] = sorted(Tracer(robot, accessor.scene, accessor.object_scope, None, extra=EXTRA).objects)
        except Exception as e:
            LIVE.last_error = f"task objects: {e!r}"

        def refresh():
            # Aim the camera, render without stepping physics (a pose change needs two renders), then read.
            LIVE.follow.aim()
            for _ in range(3):
                og.sim.render()
            capture(ev.instance_eval_states[0].obs, write_follow_video=False)

        def preview():
            # load_batch() ends with policy.reset(), which would wait for the policy server; skip it here.
            original_reset, ev.policy.reset = ev.policy.reset, (lambda: None)
            try:
                ev.load_batch({0: instance_id}, write_video=False)
            finally:
                ev.policy.reset = original_reset
            for _ in range(3):
                og.sim.render()
            refresh()

        def run(req):
            iid, idx, split = instance_id, args.instance_index, args.mode
            if req.get("instance_index") is not None:  # another public_test instance of the loaded task
                idx = int(req["instance_index"])
                iid = int(resolve_instance_ids(args.task_name, [idx], mode=args.mode)[0])
            if req.get("instance_id") is not None:  # a training instance by id (the ones with human demos)
                iid, idx, split = int(req["instance_id"]), None, "train"
            start_spec = req.get("start") or {}
            run_id = time.strftime("%Y%m%d_%H%M%S") + f"_{args.task_name}_{iid}"
            run_dir = os.path.join(args.output_root, run_id)
            json_dir, video_dir = os.path.join(run_dir, "json"), os.path.join(run_dir, "videos")
            os.makedirs(json_dir, exist_ok=True)
            os.makedirs(video_dir, exist_ok=True)
            record = {
                "run_id": run_id,
                "source": "console",
                **info,
                "instance_index": idx,
                "instance_id": iid,
                "instance_split": split,
                "start_request": start_spec,
                "label": req.get("label", ""),
                "policy_server": req.get("policy_server", ""),  # prompt-aware or official (ignores the command)
                "prompt": req["prompt"].strip(),
                "started": time.strftime("%Y-%m-%d %H:%M:%S"),
                "state": "running",
            }

            def save():
                with open(os.path.join(run_dir, "run.json"), "w") as f:
                    json.dump(record, f, indent=2, default=float)

            save()
            with LIVE.lock:
                LIVE.prompt, LIVE.prompt_log = "", []
            LIVE.step, LIVE.stop_requested, LIVE.stop_reason, LIVE.run_id = 0, False, None, run_id
            LIVE.set_prompt(req["prompt"])
            write_video = bool(req.get("video", True))
            if write_video:
                LIVE.follow_writer = create_video_writer(
                    fpath=os.path.join(video_dir, "follow.mp4"),
                    resolution=(h, w),
                    rate=30 // LIVE.capture_every,
                )
            LIVE.tracer, LIVE.tracer_factory = None, make_tracer  # created at the first policy query
            scripted = start_spec.get("mode", "default") != "default" or start_spec.get("memory", "M0") != "M0"
            LIVE.start_ctl, LIVE.start_factory = None, (make_start(start_spec) if scripted else None)
            LIVE.state, LIVE.message = "running", f"episode {run_id}"
            t0 = time.time()
            # An object still held at the end of the previous episode (assisted grasp) would follow the hand
            # through the evaluator's reset and start the next episode in mid-air: release every grasp first.
            released = []
            for arm in getattr(robot, "arm_names", []):
                try:
                    if robot._ag_obj_in_hand.get(arm) is not None:
                        released.append(arm)
                    robot.release_grasp_immediately(arm=arm)
                except Exception as e:
                    LIVE.last_error = f"release grasp ({arm}): {e!r}"
            if released:
                record["released_grasp_before_run"] = released
            # Point 3 (--extra-json): every run starts from the scene as it was loaded. The evaluator restores only the
            # task objects; furniture the robot pushed in an earlier run (a chair over the moved poster, 19 Nov) would
            # otherwise stay where it was left and differ between the memory conditions.
            if CLEAN.get("scene") is not None:
                try:
                    ev.instance_eval_states[0].env_accessor.scene.restore(json.loads(CLEAN["scene"]))
                    record["scene_restored"] = True
                except Exception as e:
                    record["scene_restore_error"] = repr(e)
                    traceback.print_exc()
            mode_before = ev.cfg.get("mode", "public_test")
            ev.cfg["mode"] = split  # the evaluator finds the instance file by this split (train: scenes/)
            try:
                results = ev.run([iid], write_video=write_video, video_path=video_dir, metrics_dir=json_dir)
                result = next(iter(results.values()))
                record["result"] = result
                chain_end = LIVE.stop_reason == "chain_end"  # a point-3 chain ended its own episode on time
                record["state"] = "stopped" if LIVE.stop_requested and not chain_end else "done"
                if chain_end:
                    record["chain_end"] = True
            except Exception as e:
                record["state"], record["error"] = "error", repr(e)
                traceback.print_exc()
            finally:
                ev.cfg["mode"] = mode_before
                if LIVE.follow_writer is not None:
                    container, stream = LIVE.follow_writer
                    for packet in stream.encode():
                        container.mux(packet)
                    container.close()
                    LIVE.follow_writer = None
            tracer, LIVE.tracer, LIVE.tracer_factory = LIVE.tracer, None, None
            ctl, LIVE.start_ctl, LIVE.start_factory = LIVE.start_ctl, None, None
            if ctl is not None:
                try:
                    record["start"] = ctl.summary()
                except Exception as e:
                    record["start_error"] = repr(e)
            elif start_spec:
                record["start_error"] = LIVE.last_error
            if tracer is not None:
                try:
                    tracer.save(os.path.join(run_dir, "trace.jsonl"))
                    record["trace_summary"] = tracer.summary()
                except Exception as e:
                    record["trace_error"] = repr(e)
                    traceback.print_exc()
            record["prompt_log"] = LIVE.prompt_log
            record["wall_time_s"] = round(time.time() - t0, 1)
            record["ended"] = time.strftime("%Y-%m-%d %H:%M:%S")
            save()
            res = record.get("result", {})
            LIVE.last_run = {
                "run_id": run_id,
                "state": record["state"],
                "success": res.get("success"),
                "q_score": res.get("q_score", {}).get("final"),
                "steps": res.get("steps"),
                "failure_reason": res.get("failure_reason"),
                "path_m": record.get("trace_summary", {}).get("path_m"),
                "handover_step": (record.get("start") or {}).get("handover_step"),
                "end_room": record.get("trace_summary", {}).get("end", {}).get("room"),
                "dir": run_dir,
            }
            print(f">>> run finished: {LIVE.last_run}", flush=True)
            LIVE.stop_requested = False

        try:
            LIVE.message = "preparing the first view"
            preview()
        except Exception as e:
            LIVE.last_error = f"preview: {e!r}"
            traceback.print_exc()
        if extra.get("objects"):  # the clean scene every point-3 run starts from (see run())
            try:
                CLEAN["scene"] = ev.instance_eval_states[0].env_accessor.scene.save()  # JSON string (TorchEncoder)
                print(f">>> clean scene saved ({len(CLEAN['scene']) / 1e6:.1f} MB)", flush=True)
            except Exception as e:
                LIVE.last_error = f"clean scene: {e!r}"
                traceback.print_exc()
        LIVE.state, LIVE.message = "idle", f"ready: {args.task_name} instance {instance_id}"
        print(">>> ready", flush=True)

        while True:
            try:
                cmd, body = COMMANDS.get(timeout=0.5)
            except queue.Empty:
                continue
            if cmd == "shutdown":
                LIVE.state, LIVE.message = "stopping", "shutting down"
                break
            try:
                if cmd == "run":
                    run(body)
                elif cmd == "preview":
                    LIVE.state = "loading"
                    preview()
                elif cmd == "refresh":
                    refresh()
            except Exception as e:
                LIVE.last_error = f"{cmd}: {e!r}"
                traceback.print_exc()
            LIVE.state = "idle"
            LIVE.message = f"ready: {args.task_name} instance {instance_id}"
    server.shutdown()


if __name__ == "__main__":
    main()
