"""System: container, GPU, policy server, sim server, logs, and the exact commands the console ran."""

import streamlit as st

from pm import config as C
from pm import prompts, services, sim, ui
from pm.shell import tail


def page():
    st.title("System")
    c = services.container()
    p = services.procs()

    # ---------------------------------------------------------- container + GPU
    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Container")
        st.markdown(f"`{C.CONTAINER}` — {ui.badge(c['status'] == 'running', c['status'], c['status'])}"
                    + (f" since {c['started']} UTC" if c["started"] else ""))  # fmt: skip
        b1, b2, b3 = st.columns(3)
        if c["status"] == "missing":
            if b1.button("Create container", type="primary"):
                ui.report(*services.container_create(), "container created")
                st.rerun()
        else:
            if b1.button("Start", disabled=c["status"] == "running"):
                ui.report(*services.container_start(), "container started")
                st.rerun()
            if b2.button("Stop", disabled=c["status"] != "running", help="Stops every process inside it"):
                ui.report(*services.container_stop(), "container stopped")
                st.rerun()
        st.caption(f"Volumes: {C.PM_ROOT}/root_home → /root, {C.PM_ROOT}/workspace → /workspace")
    with right:
        st.subheader("GPU")
        g = services.gpu()
        if g:
            st.write(f"{g['name']} · driver {g['driver']}")
            st.progress(min(g["used_gb"] / g["total_gb"], 1.0), text=f"{g['used_gb']:.1f} / {g['total_gb']:.0f} GB used · {g['util']}% busy")
        else:
            st.write("nvidia-smi not available")

    if c["status"] != "running":
        st.info("Start the container to manage the servers.")
        _command_log()
        return

    st.divider()
    # ---------------------------------------------------------- policy server
    pol = services.policy_status(p)
    st.subheader("Policy server (π0.5)")
    state = "ready" if pol["ready"] else "loading" if pol["running"] else "stopped"
    st.markdown(f"{ui.badge(pol['running'], state)} on port {C.POLICY_PORT}"
                + (" · prompt-aware" if pol["prompt_aware"] else " · official serve_b1k (ignores typed commands)" if pol["running"] else ""))  # fmt: skip
    if pol["cmd"]:
        st.code(pol["cmd"], language="bash")
    keys = list(C.POLICIES)
    key = st.selectbox("Checkpoint", keys, format_func=lambda k: C.POLICIES[k]["label"])
    b1, b2, _ = st.columns([1, 1, 3])
    if b1.button("Start policy server", disabled=pol["running"], type="primary"):
        ui.report(*services.start_policy(key), "policy server starting (1-2 min)")
    if b2.button("Stop policy server", disabled=not pol["running"]):
        ui.report(*services.stop_policy(), "policy server stopping")

    st.divider()
    # ---------------------------------------------------------- sim server
    st.subheader("Sim server (Isaac Sim + BEHAVIOR task)")
    s = sim.status()
    if s:
        info = s.get("info", {})
        st.markdown(f"{ui.badge(True, s['state'])} — scene {info.get('task', '')} instance {info.get('instance_id', '')}"
                    + (" (whole house)" if info.get("full_scene") else "") + f" · {s.get('message', '')}")  # fmt: skip
        st.caption("To load another scene, use Live → 1 · Scene (it stops this one and starts the new one).")
        if st.button("Stop sim server"):
            ui.report(*services.stop_sim(), "sim server stopping")
    elif p["sim"]:
        st.markdown(f"{ui.badge(True, 'starting')} — process is up, HTTP endpoint not yet")
    else:
        st.markdown(ui.badge(False))
        names = prompts.task_names()
        st_state = services.load_state()
        default_task = st_state.get("sim_task", "turning_on_radio")
        c1, c2 = st.columns([3, 1])
        task = c1.selectbox("Scene (BEHAVIOR task)", names, format_func=prompts.scene_label, key="sys_task",
                            index=names.index(default_task) if default_task in names else 0)  # fmt: skip
        idx = c2.number_input("Instance index", 0, 19, int(st_state.get("sim_instance_index", 0)), key="sys_idx")
        full = st.checkbox("Load the whole house (default: only the task's rooms, like the official evaluator)",
                           value=bool(st_state.get("sim_full_scene", False)), key="sys_full")  # fmt: skip
        if st.button("Start sim server", disabled=bool(p["eval"])):
            label = C.POLICIES.get(pol.get("key") or "", {}).get("label", "")
            ui.report(*services.start_sim(task, idx, label, full), "sim server starting (3-5 min)")
    if p["eval"]:
        st.warning(f"Official evaluator running (Benchmark page): {p['eval'][0][1][:160]}")

    st.divider()
    # ---------------------------------------------------------- logs
    st.subheader("Logs")
    logs = sorted((C.CONSOLE_OUT / "logs").glob("*.log")) + sorted((C.CONSOLE_OUT / "bench").glob("*/eval.log"))[-5:]
    if logs:
        choice = st.selectbox("Log file", logs, format_func=lambda x: str(x.relative_to(C.OUTPUTS)))
        n = st.slider("Lines", 20, 400, 80, 20)
        st.code(tail(choice, n), language="log")
        st.button("Refresh")
    _command_log()


def _command_log():
    with st.expander("Command log (what this console ran in this browser session)"):
        for e in reversed(st.session_state.get("cmd_log", [])):
            st.markdown(f"`{e['time']}` exit {e['rc']}")
            st.code(e["cmd"], language="bash")
            if e["out"]:
                st.text(e["out"][-800:])
