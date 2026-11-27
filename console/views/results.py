"""Results: every run in one table, success rates, and the videos."""

import json
from pathlib import Path

import pandas as pd
import streamlit as st

from pm import prompts, results, ui

EXPLAIN = (
    "**scene** is the BEHAVIOR task that was loaded in the simulator. **success** and **q_score** always measure "
    "that scene's goal (its BDDL goal), never the typed command. **matches_goal = no** means the robot was told "
    "something else, so success only says whether it happened to do the scene's task; judge those runs from the "
    "videos. **trained_on_scene = no** means the checkpoint never learned this scene's task. "
    "From the trace (Live runs since 14 Nov): **reached** = task objects that came within 1.5 m of the robot and "
    "into the head camera's view (Reach), **grasped**, **path_m** = distance the base drove, **end_room**."
)


def page():
    st.title("Results")
    rows = results.scan()
    if not rows:
        st.info("No results yet.")
        return
    df = pd.DataFrame(rows)
    for col in ("q_score", "steps", "sim_time_s", "instance"):
        df[col] = pd.to_numeric(df[col], errors="coerce")

    c1, c2, c3 = st.columns(3)
    sources = c1.multiselect("Source", sorted(df.source.unique()), default=sorted(df.source.unique()))
    scenes = c2.multiselect("Scene", sorted(t for t in df.scene.unique() if t), default=[])
    text = c3.text_input("Search command / label")
    view = df[df.source.isin(sources)]
    if scenes:
        view = view[view.scene.isin(scenes)]
    if text:
        mask = (
            view.prompt.str.contains(text, case=False, na=False)
            | view.command_used.str.contains(text, case=False, na=False)
            | view.label.str.contains(text, case=False, na=False)
        )
        view = view[mask]
    st.caption(EXPLAIN)

    st.subheader("Success rate by scene, command used and policy")
    st.caption(
        "\"Command used\" is what the policy received. Runs sent to the official serve_b1k.py, and all official "
        "benchmark runs, use the server's default (the scene's official command), whatever was typed."
    )
    done = view[view.success.notna()]
    if len(done):
        agg = (
            done.assign(success=done.success.astype(bool))
            .groupby(["scene", "command_used", "matches_goal", "start", "memory", "policy", "source"], dropna=False)
            .agg(runs=("success", "size"), success_rate=("success", "mean"), mean_q=("q_score", "mean"),
                 mean_steps=("steps", "mean"))
            .reset_index()
        )  # fmt: skip
        ui.dataframe(agg, hide_index=True)

    st.subheader("Runs")
    cols = ["when", "source", "scene", "instance", "start", "memory", "command_used", "matches_goal", "success", "q_score", "steps",
            "reached", "grasped", "path_m", "end_room", "policy", "trained_on_scene", "goal", "prompt", "label",
            "sim_time_s", "failure", "state", "run"]  # fmt: skip
    shown = view[cols].reset_index(drop=True)
    event = ui.dataframe(shown, hide_index=True, on_select="rerun", selection_mode="single-row", key="results_table")
    selected = event.selection.rows if event is not None and hasattr(event, "selection") else []
    if not selected:
        st.caption("Select a row to see its videos and files.")
        return
    row = view.reset_index(drop=True).iloc[selected[0]]
    st.subheader(f"{row['run']}")
    st.write(f"**Scene (task loaded):** `{row['scene']}` · instance {row['instance']}")
    st.write(f"**Command used by the policy:** {row['command_used'] or '—'}")
    if row["prompt"] and row["prompt"] != row["command_used"]:
        st.write(f"**Typed / requested:** {row['prompt']}")
    st.write(
        f"**Success on the scene's goal:** {row['success']} · q_score {row['q_score']}"
        + (" · the command was different from the goal, so this does not say whether the robot obeyed"
           if row["matches_goal"] == "no" else "")
    )  # fmt: skip
    if row["policy"]:
        st.write(f"**Policy:** {row['policy']}" + (" (not trained on this scene)" if row["trained_on_scene"] == "no" else ""))
    with st.expander("Scene goal (BDDL)"):
        st.code(prompts.bddl_goal(row["scene"]) or "(BDDL file not found)", language="lisp")
    st.caption(f"Run folder (host): {row['dir']} · videos in videos/")
    vids = results.videos(row["dir"])
    if vids:
        tabs = st.tabs([results.video_label(v) for v in vids])
        for tab, v in zip(tabs, vids):
            with tab:
                st.video(str(v))
    else:
        st.write("No videos for this run.")
    for name in ("run.json", "bench.json"):
        path = Path(row["dir"]) / name
        if path.exists():
            with st.expander(name):
                st.json(json.loads(path.read_text()))
