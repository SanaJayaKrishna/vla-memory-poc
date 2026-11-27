"""Small Streamlit helpers that work across Streamlit versions."""

import streamlit as st


def image(data, caption=None):
    try:
        st.image(data, caption=caption, width="stretch")
    except Exception:
        st.image(data, caption=caption, use_container_width=True)


def dataframe(df, **kw):
    try:
        return st.dataframe(df, width="stretch", **kw)
    except Exception:  # older Streamlit: width must be an int
        return st.dataframe(df, use_container_width=True, **kw)


def report(rc, out, ok_text=None):
    """Show the result of an action and the command that ran it."""
    last = st.session_state.get("last_cmd")
    if rc == 0:
        st.toast(ok_text or "done")
    else:
        st.error(out or "failed")
    if last:
        st.caption("Ran:")
        st.code(last["cmd"], language="bash")


def badge(ok, yes="running", no="stopped"):
    return f":green[● {yes}]" if ok else f":gray[○ {no}]"
