"""Live: choose the scene, give the robot a command, watch it, run / stop episodes.

Scene and command are separate on purpose:
  1 · Scene    the BEHAVIOR task the sim server has loaded: house, rooms, objects, robot start pose, and the
               BDDL goal that success / q_score are computed against. Changing it restarts the sim server.
  2 · Command  the text sent to the VLA. It never changes the scene or the goal.
"""

import time

import streamlit as st

from pm import config as C
from pm import prompts, results, services, sim, ui
from pm.shell import tail

FRAME_LABELS = {"head": "Head camera (π0.5 input)", "left_wrist": "Left wrist", "right_wrist": "Right wrist"}
SIM_LOG = C.CONSOLE_OUT / "logs" / "sim_server.log"
FULL_HELP = (
    "Off (default, same as the official evaluator): only the rooms the task needs are loaded. "
    "On: every room of the house, so commands can send the robot elsewhere. Slower to load; not tested yet."
)


def page():
    st.title("Live")
    status = sim.status()
    if status is None:
        _start_panel()
        return

    info = status.get("info", {})
    task = info.get("task", "")
    pol = services.policy_status()
    _scene_banner(status, info)
    _policy_warning(pol, task)

    view, controls = st.columns([3, 2], gap="large")
    with view:
        _live_view()
    with controls:
        _scene_panel(status, info, pol)
        _command_panel(status, task, pol)
        _camera_panel(status)
        _session_panel(info)


def _policy_label(pol):
    return C.POLICIES.get(pol.get("key") or "", {}).get("label", "official serve_b1k" if pol["running"] else "")


def _rooms_text(task, full_scene):
    if full_scene:
        return "whole house"
    rooms = prompts.task_rooms().get(task, [])
    return ", ".join(r.removesuffix("_0").replace("_", " ") for r in rooms) or "task rooms"


def _scene_banner(status, info):
    task = info.get("task", "?")
    goal = prompts.official_command(task)
    pend = services.pending_sim()
    if pend:
        st.warning(f"Switching scene to **{pend['task']}**: the current scene is closing, then the new one loads "
                   "(3–5 min). This page follows it.")  # fmt: skip
    loading = status["state"] in ("starting", "loading")
    st.info(
        f"**Scene {'loading' if loading else 'loaded'}:** `{task}` · instance {info.get('instance_id', '?')} · "
        f"rooms: {_rooms_text(task, info.get('full_scene'))}  \n"
        "**Success is checked against this scene's goal:** "
        + (f"“{goal}”" if goal else "its BDDL goal (under 1 · Scene)")
        + " — typing a different command changes neither the scene nor this goal."
    )


@st.fragment(run_every=0.7)
def _live_view():
    s = sim.status()
    if s is None:
        st.rerun(scope="app")  # the sim server closed (scene change or stop): show the start / switching panel
    prev = st.session_state.get("_live_prev_state")
    st.session_state["_live_prev_state"] = s["state"]
    if prev is not None and prev != s["state"] and s["state"] == "idle":
        st.rerun(scope="app")  # refresh the controls when an episode ends or a scene finishes loading

    info = s.get("info", {})
    max_steps = s.get("max_steps") or 0
    c1, c2, c3 = st.columns(3)
    c1.metric("State", s["state"])
    step = min(s["step"], max_steps) if max_steps else s["step"]
    c2.metric("Step", f"{step} / {max_steps}" if max_steps else step)
    c3.metric("Sim time", f"{step / 30:.1f} s")
    if s["state"] in ("running", "stopping") and max_steps:
        st.progress(min(s["step"] / max_steps, 1.0))
    st.caption(f"Scene {info.get('task', '')} · instance {info.get('instance_id', '')} · {s.get('message', '')}")
    if s["state"] in ("starting", "loading"):
        st.caption("sim_server.log (last lines)")
        st.code(tail(SIM_LOG, 6), language="log")
    if s.get("prompt"):
        st.markdown(f"**Command:** {s['prompt']}")

    follow = sim.frame("follow")
    if follow:
        ui.image(follow, caption=f"Third-person camera ({s.get('camera', {}).get('mode', 'follow')})")
    else:
        st.info("No frame yet.")
    cols = st.columns(3)
    for col, name in zip(cols, ("head", "left_wrist", "right_wrist")):
        data = sim.frame(name)
        with col:
            if data:
                ui.image(data, caption=FRAME_LABELS[name])
    if s.get("last_error"):
        st.caption(f":orange[last warning: {s['last_error']}]")


def _policy_warning(pol, task):
    key = next((k for k, v in C.POLICIES.items() if task in v["tasks"]), next(iter(C.POLICIES)))
    if not pol["running"]:
        st.warning("No policy server is running.")
        if st.button(f"Start {C.POLICIES[key]['label']}", key="live_start_policy", type="primary"):
            ui.report(*services.start_policy(key), "policy server starting (1-2 min)")
    elif not pol["ready"]:
        st.info("The policy server is still loading its checkpoint (1–2 min). The sidebar shows 'ready' when done.")
    elif not pol["prompt_aware"]:
        st.warning(
            "The running policy server is the official `serve_b1k.py`: it **ignores the command you type** and always "
            "uses its own task prompt. Runs made now are labelled “command ignored”."
        )
        if st.button("Switch to the prompt-aware π0.5 server (same checkpoint)", key="live_switch_policy", type="primary"):
            with st.spinner("stopping the official server, starting the prompt-aware one…"):
                rc, out = services.switch_policy(key)
            ui.report(rc, out, "prompt-aware server starting (1-2 min)")
    key = pol.get("key")
    if key and task and task not in C.POLICIES[key]["tasks"]:
        trained = ", ".join(C.POLICIES[key]["tasks"])
        st.warning(
            f"The VLA is fine-tuned on **{trained}** only. It does receive your command, but it never learned "
            f"`{task}` or other commands, so expect the behaviour it learned for {trained}, whatever you type. "
            "Other scenes need a multi-task checkpoint (Comet, Step 4)."
        )


def _scene_panel(status, info, pol):
    st.subheader("1 · Scene")
    st.caption(
        "The BEHAVIOR task loaded in the simulator: house, rooms, objects, robot start pose and the goal that "
        "success is checked against. Changing it restarts the sim server (3–5 min)."
    )
    task = info.get("task", "")
    names = prompts.task_names()
    if task and task not in names:
        names = [task] + names
    loaded = (task, int(info.get("instance_index") or 0), bool(info.get("full_scene", False)))
    if st.session_state.get("_live_loaded") != loaded:  # the loaded scene changed: show it in the widgets
        st.session_state["_live_loaded"] = loaded
        st.session_state["live_scene"], st.session_state["live_scene_idx"], st.session_state["live_full"] = loaded
    sel = st.selectbox("Scene (BEHAVIOR task)", names, format_func=prompts.scene_label, key="live_scene")
    c1, c2 = st.columns([1, 1])
    idx = c1.number_input("Instance index (public_test 0–19)", 0, 19, key="live_scene_idx")
    full = c2.checkbox("Load the whole house", key="live_full", help=FULL_HELP)
    choice = (sel, int(idx), bool(full))
    changed = choice != loaded
    busy = status["state"] != "idle"
    pending = services.pending_sim()
    if changed:
        goal = prompts.official_command(sel)
        st.info(
            f"**Load this scene** closes `{task}` and loads `{sel}` (3–5 min"
            + (", longer for the whole house" if full else "")
            + "). "
            + (f"Its official command: “{goal}”" if goal else "It has no published command; its goal is BDDL only.")
        )
    if st.button("Load this scene", type="primary" if changed else "secondary", key="live_load_scene",
                 disabled=not changed or busy or bool(pending),
                 help="Stop the running episode first." if busy else None):  # fmt: skip
        rc, out = services.request_scene(sel, idx, _policy_label(pol), full)
        ui.report(rc, out, f"switching to {sel}: closing the current scene")
    with st.expander(f"Goal of {task} (what success is checked against)"):
        st.code(prompts.bddl_goal(task) or "(BDDL file not found)", language="lisp")
        st.caption("BEHAVIOR checks this BDDL goal at every step; q_score is the fraction of it satisfied.")


def _command_panel(status, task, pol):
    st.subheader("2 · Command")
    st.caption(
        "The text sent to the VLA with every observation. A preset only fills the box; what is in the box when "
        "you press Run is what the robot gets. It does not change the scene or its goal."
    )
    presets = prompts.presets(task)
    labels = [label for label, _ in presets]
    if st.session_state.get("live_preset") not in labels:
        st.session_state.pop("live_preset", None)
    choice = st.selectbox("Preset (fills the box below)", labels, key="live_preset")
    if st.session_state.get("_live_last_preset") != (task, choice):
        st.session_state["live_cmd"] = dict(presets)[choice]
        st.session_state["_live_last_preset"] = (task, choice)
    text = st.text_area("Command sent to the VLA", key="live_cmd", height=110)
    goal = prompts.official_command(task)
    if text.strip() and not prompts.same_command(text, goal):
        st.caption(
            f":orange[This is not the scene's own command. The run's success and q_score still measure "
            f"`{task}`'s goal, so they tell whether the robot did {task}, not whether it obeyed. "
            "Judge obedience from the videos.]"
        )
    label = st.text_input("Run label (optional, stored with the run)", key="live_label")
    video = st.checkbox("Record videos (robot cameras + third-person)", value=True, key="live_video")
    extra = _start_options(status)

    running = status["state"] in ("running", "queued", "stopping")
    idle = status["state"] == "idle" and not services.pending_sim()
    b1, b2, b3 = st.columns(3)
    if b1.button("▶ Run", type="primary", disabled=not idle or not text.strip(), key="live_run"):
        if pol["prompt_aware"]:
            server = f"prompt-aware: {C.POLICIES.get(pol.get('key') or '', {}).get('label', 'serve_b1k_prompt.py')}"
        else:
            server = "official serve_b1k.py (ignores the typed command)"
            label = ("[command ignored: official serve_b1k] " + label).strip()
        payload = {"prompt": text, "label": label, "video": video, "policy_server": server, **extra}
        ok, msg = sim.post("/run", payload)
        st.toast("episode started" if ok else msg)
        st.rerun()
    if b2.button("Change command", disabled=not running or not text.strip(), key="live_change",
                 help="Send this command now; the policy replans on its next step."):  # fmt: skip
        ok, msg = sim.post("/prompt", {"prompt": text})
        st.toast("command changed" if ok else msg)
    if b3.button("■ Stop", disabled=not running, key="live_stop"):
        ok, msg = sim.post("/stop")
        st.toast("stopping…" if ok else msg)

    last = status.get("last_run") or results.latest_console_run()
    if last:
        _last_run(last, task)
    if status.get("prompt_log") and len(status["prompt_log"]) > 1:
        with st.expander("Command changes in this run"):
            for p in status["prompt_log"]:
                st.write(f"step {p['step']}: {p['prompt']}")


START_MODES = {
    "default": "Benchmark start pose",
    "face": "V0 · start facing the target",
    "away": "V1 · start facing away (target never seen)",
    "look_away": "V2 · look at the target 2 s, then turn away",
    "tour": "V3 · tour the rooms, then start in another room",
}
MEMORIES = {"M0": "M0 · no memory", "M5": "M5 · oracle (true position)", "M4": "M4 · 3D object map"}


def _start_options(status):
    """Extra /run fields: another instance of the loaded task, and the start condition + memory block (pm_memory.py)."""
    info = status.get("info", {})
    objects = info.get("task_objects")
    with st.expander("Start condition & memory (Steps 4–7)"):
        if objects is None:
            st.caption("This sim server was started before start conditions existed. Reload the scene (1 · Scene) "
                       "to use them.")  # fmt: skip
            return {}
        c1, c2 = st.columns(2)
        same = int(info.get("instance_index") or 0)
        idx = c1.number_input("Instance index for this run", 0, 19, same, key="run_idx",
                              help="Runs another public_test instance of the loaded task without reloading the scene.")  # fmt: skip
        mode = c2.selectbox("Start", list(START_MODES), format_func=START_MODES.get, key="run_mode")
        target, memory = None, "M0"
        if mode != "default":
            c3, c4 = st.columns(2)
            target = c3.selectbox("Target object", objects, key="run_target",
                                  format_func=results.short_obj)  # fmt: skip
            memory = c4.selectbox("Memory block", list(MEMORIES), format_func=MEMORIES.get, key="run_memory",
                                  disabled=mode in ("face", "away"),
                                  help="Used at hand-over for V2 and V3: the robot is turned (V3: driven) towards the "
                                       "memory's answer, then the VLA takes over.")  # fmt: skip
        st.caption(
            "π0.5 gets control after the scripted part; `tools/analyze.py` measures Reach and distances only after "
            "that hand-over. Details: handbook §7.9."
        )
    out = {}
    if idx != same:
        out["instance_index"] = int(idx)
    if mode != "default":
        out["start"] = {"mode": mode, "target": target, "look_steps": 60,
                        "memory": "M0" if mode in ("face", "away") else memory}  # fmt: skip
    return out


def _last_run(last, task):
    """Result line of the last finished run and its videos, playable here.

    Rendered outside the 0.7 s live fragment, so the players are not reset while you watch; the page reruns
    once when an episode ends, which brings in the new run's videos.
    """
    scene = last.get("task") or task
    icon = "✅" if last.get("success") else "⏹️" if last.get("state") == "stopped" else "❌"
    st.markdown(
        f"**Last run** {icon} `{last['run_id']}` — success on {scene}'s goal: **{last.get('success')}**, "
        f"q_score: {last.get('q_score')}, steps: {last.get('steps')}"
        + (f", reason: {last['failure_reason']}" if last.get("failure_reason") else "")
    )
    run_dir = results.console_run_dir(last["run_id"])
    vids = results.videos(run_dir)
    if not vids:
        st.caption(f"No videos for this run (Record videos was off). Folder: {run_dir}")
        return
    tabs = st.tabs([results.video_label(v) for v in vids])
    for tab, v in zip(tabs, vids):
        with tab:
            st.video(str(v))
    st.caption(f"Folder on gpu-host: {run_dir} · older runs: Results page.")


def _camera_panel(status):
    with st.expander("Third-person camera"):
        st.caption(
            "The camera rides with the robot. A grey picture means it is inside a lamp, wall or ceiling: lower the "
            "height or shorten the distance. Far behind the robot can land in the next room."
        )
        cam = status.get("camera", {"mode": "follow", "distance": 0.7, "height": 2.1})
        mode = st.radio("Mode", ["follow", "overhead"], index=0 if cam.get("mode") != "overhead" else 1,
                        horizontal=True, key="cam_mode")  # fmt: skip
        dist = st.slider("Distance behind the robot (m)", 0.0, 4.0, float(cam.get("distance", 0.7)), 0.1,
                         key="cam_dist", disabled=mode == "overhead")  # fmt: skip
        height = st.slider("Height above the floor (m)", 0.5, 4.0, float(cam.get("height", 2.1)), 0.1,
                           key="cam_height")  # fmt: skip
        if st.button("Apply camera", key="cam_apply"):
            ok, msg = sim.post("/camera", {"mode": mode, "distance": dist, "height": height})
            st.toast("camera updated" if ok else msg)


def _session_panel(info):
    with st.expander("Simulator session"):
        st.write(
            f"Scene **{info.get('task', '?')}**, {info.get('mode', '')} index {info.get('instance_index', '?')} "
            f"(instance id {info.get('instance_id', '?')}), {_rooms_text(info.get('task', ''), info.get('full_scene'))}, "
            f"policy `{info.get('policy', '')}` {info.get('policy_label', '')}"
        )
        c1, c2 = st.columns(2)
        if c1.button("Reload the start pose", key="sess_preview", help="Reload the task instance and refresh the view"):
            ok, msg = sim.post("/preview")
            st.toast("reloading…" if ok else msg)
        if c2.button("Stop the sim server", key="sess_stop"):
            rc, out = services.stop_sim()
            ui.report(rc, out, "sim server stopping")


def _start_panel():
    p = services.procs()
    pend = services.pending_sim()
    if pend:
        _switching_panel(p, pend)
        return
    st.info("The sim server is not running. It keeps one scene (BEHAVIOR task) loaded so episodes start in seconds.")
    if p["eval"]:
        st.warning("An official evaluation is using the GPU (Benchmark page). Start the sim server after it ends.")
    if p["sim"] or _just_started():
        st.info("The sim server process is starting; its HTTP endpoint is not up yet. This page refreshes itself.")
        _auto_refresh()
        return
    names = prompts.task_names()
    state = services.load_state()
    default_task = state.get("sim_task", "turning_on_radio")
    task = st.selectbox("Scene (BEHAVIOR task) to load", names, format_func=prompts.scene_label,
                        index=names.index(default_task) if default_task in names else 0)  # fmt: skip
    c1, c2 = st.columns(2)
    idx = c1.number_input("Instance index (public_test 0–19)", 0, 19, int(state.get("sim_instance_index", 0)))
    full = c2.checkbox("Load the whole house", value=bool(state.get("sim_full_scene", False)), help=FULL_HELP)
    goal = prompts.official_command(task)
    st.caption(f"Official command: “{goal}”" if goal else "No published command for this task (BDDL goal only).")
    if st.button("Start the sim server", type="primary", disabled=bool(p["eval"])):
        rc, out = services.start_sim(task, idx, _policy_label(services.policy_status(p)), full)
        if rc == 0:
            st.session_state["_sim_start_t"] = time.time()
            st.rerun()
        ui.report(rc, out)
    st.caption(
        "Loading takes 3–5 minutes. Only one Isaac Sim can use the GPU at a time, so the Benchmark page is "
        "blocked while the sim server runs."
    )


def _switching_panel(p, pend):
    """A scene change is pending: wait for the old sim server to exit, then start the new scene."""
    if not p["sim"]:
        rc, out = services.start_pending()
        if rc == 0:
            st.session_state["_sim_start_t"] = time.time()
            st.rerun()
        ui.report(rc, out)
        return
    waited = time.time() - float(pend.get("time") or time.time())
    st.info(
        f"Switching scene to **{pend['task']}** (instance index {pend['index']}"
        + (", whole house" if pend.get("full_scene") else "")
        + f"). The previous sim server is closing ({waited:.0f} s so far); the new scene then loads by itself "
        "(3–5 min). You can leave this page; come back to finish the switch."
    )
    c1, c2 = st.columns(2)
    if c1.button("Cancel the scene change", key="sw_cancel"):
        services.cancel_pending()
        st.rerun()
    if waited > 120 and c2.button("Force-close the old sim server", key="sw_kill",
                                  help="It has not exited 2 min after the shutdown request."):  # fmt: skip
        ui.report(*services.kill_sim(), "old sim server killed")
    _auto_refresh()


def _just_started(window_s=60):
    """True for a minute after this browser session started the sim server (the process may not be listed yet)."""
    return time.time() - st.session_state.get("_sim_start_t", 0) < window_s


@st.fragment(run_every=3)
def _auto_refresh():
    if sim.status() is not None:
        st.rerun(scope="app")
    if not services.procs()["sim"] and (services.pending_sim() or not _just_started()):
        st.rerun(scope="app")  # old sim server gone (start the pending scene), or the start failed (show the form)
    st.caption("sim_server.log (last lines)")
    st.code(tail(SIM_LOG, 6), language="log")
