"""Benchmark: run BEHAVIOR's official evaluator (unchanged) in the background."""

import streamlit as st

from pm import config as C
from pm import prompts, services, ui
from pm.shell import tail


def page():
    st.title("Benchmark (official evaluator)")
    st.caption(
        "Runs `python -m omnigibson.eval.eval` unchanged against the running policy server. The evaluator sends no "
        "command, so the policy uses its own task prompt. Results go to outputs/console/bench/ and the Results page."
    )
    if services.container()["status"] != "running":
        st.info("The container is not running (System page).")
        return
    p = services.procs()
    pol = services.policy_status(p)

    if p["eval"]:
        st.success("An evaluation is running.")
        st.code(p["eval"][0][1], language="bash")
        if st.button("■ Stop the evaluation"):
            ui.report(*services.stop_bench(), "stopping (the evaluator writes what it has)")
        _bench_log()
        return

    if p["sim"]:
        st.warning("The sim server holds the GPU. Stop it on the Live or System page to run a benchmark.")
    if not pol["ready"]:
        st.warning("No policy server is ready (System page).")

    names = prompts.task_names()
    lengths = dict(prompts.tasks())
    task = st.selectbox("Task", names, index=names.index("turning_on_radio") if "turning_on_radio" in names else 0)
    key = pol.get("key")
    if key and task not in C.POLICIES[key]["tasks"]:
        st.warning(f"The loaded checkpoint was trained only on {C.POLICIES[key]['tasks']}.")
    cmd_text = prompts.benchmark_prompts().get(task)
    if cmd_text:
        st.markdown(f"**Official command:** {cmd_text}")
    if lengths.get(task):
        st.caption(f"Timeout = 1.5 × human demos = {int(lengths[task] * 1.5)} steps ({lengths[task] * 1.5 / 30:.0f} s simulated)")
    indices = st.multiselect("public_test instance indices (each runs in its own parallel environment)", list(range(20)), default=[0])
    rollouts = st.number_input("Rollouts per instance", 1, 10, 1)
    video = st.checkbox("Write videos", value=True)
    label = st.text_input("Label", value=C.POLICIES.get(key or "", {}).get("label", ""))
    if st.button("▶ Run official evaluation", type="primary", disabled=bool(p["sim"]) or not pol["ready"] or not indices):
        ui.report(*services.start_bench(task, indices, rollouts, label, video), "evaluation started")
    _bench_log()


def _bench_log():
    state = services.load_state()
    bench_dir = state.get("bench_dir")
    if not bench_dir:
        return
    host_dir = C.WORKSPACE / bench_dir.removeprefix("/workspace/")
    st.subheader(f"Latest: {host_dir.name}")
    st.code(tail(host_dir / "eval.log", 40), language="log")
    st.button("Refresh")
