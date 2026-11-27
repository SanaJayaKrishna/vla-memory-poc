"""Terminals: browser terminals (ttyd) attached to tmux sessions on the gpu-host host."""

import re
import shutil

import requests
import streamlit as st
import streamlit.components.v1 as components

from pm import config as C
from pm.shell import run

DEFAULT_SESSION = "persistentmemory"  # the tmux session from the runbook (Step 1)


def _sessions():
    if not shutil.which("tmux"):
        return []
    rc, out = run(["tmux", "ls", "-F", "#{session_name}"], log=False)
    return [s for s in out.splitlines() if s and rc == 0 and s != "pm-console"]


def _ttyd_up():
    try:
        return requests.get(f"http://127.0.0.1:{C.TTYD_PORT}/", timeout=1).ok
    except requests.RequestException:
        return False


def page():
    st.title("Terminals")
    if not _ttyd_up():
        st.error(f"The terminal service (ttyd) is not running on port {C.TTYD_PORT}. Start the console with `./run.sh start`.")
        return
    st.caption(
        "Each tab is a tmux session on gpu-host, so it keeps running when you close the page. "
        "Inside one, `docker exec -it persistent_memory bash` enters the container."
    )
    sessions = _sessions()
    open_tabs = st.session_state.setdefault("term_tabs", [DEFAULT_SESSION] if DEFAULT_SESSION in sessions else ["pm-1"])

    c1, c2, c3 = st.columns([2, 2, 1])
    add = c1.selectbox("Open an existing session", ["—"] + [s for s in sessions if s not in open_tabs])
    if add != "—":
        open_tabs.append(add)
        st.rerun()
    new_name = c2.text_input("…or a new session", placeholder="e.g. pm-2")
    if c3.button("Open", disabled=not new_name):
        name = re.sub(r"[^A-Za-z0-9_-]", "-", new_name.strip())
        if name and name not in open_tabs:
            open_tabs.append(name)
        st.rerun()

    if not open_tabs:
        st.info("No terminal open.")
        return
    height = st.slider("Terminal height (px)", 300, 1200, 620, 20)
    tabs = st.tabs(open_tabs)
    for tab, name in zip(tabs, list(open_tabs)):
        with tab:
            src = f"{C.TTYD_URL}/?arg={name}"
            if hasattr(st, "iframe"):  # Streamlit >= 1.5x; components.v1.iframe is deprecated
                st.iframe(src, height=height)
            else:
                components.iframe(src, height=height, scrolling=False)
            b1, b2, _ = st.columns([1, 1, 4])
            if b1.button("Close tab", key=f"close_{name}", help="The tmux session keeps running"):
                open_tabs.remove(name)
                st.rerun()
            if b2.button("Kill session", key=f"kill_{name}", help=f"tmux kill-session -t {name}"):
                run(["tmux", "kill-session", "-t", name])
                open_tabs.remove(name)
                st.rerun()
    st.caption(f"Terminal URL as your browser sees it: {C.TTYD_URL} (forward port {C.TTYD_PORT} together with the app port).")
