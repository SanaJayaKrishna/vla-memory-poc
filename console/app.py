"""PM console: one entry point for the VLA + memory POC on gpu-host.

Start with ./run.sh start (Streamlit on 127.0.0.1:8510, ttyd terminals on 127.0.0.1:7681),
then open http://localhost:8510 through an SSH tunnel.
"""

import streamlit as st

st.set_page_config(page_title="PM Console", page_icon="🤖", layout="wide")

from pm import config as C  # noqa: E402
from pm import services, sim, ui  # noqa: E402
from views import benchmark, live, results, system, terminal  # noqa: E402

pages = [
    st.Page(live.page, title="Live", icon=":material/smart_toy:", url_path="live", default=True),
    st.Page(system.page, title="System", icon=":material/dns:", url_path="system"),
    st.Page(benchmark.page, title="Benchmark", icon=":material/fact_check:", url_path="benchmark"),
    st.Page(results.page, title="Results", icon=":material/table_chart:", url_path="results"),
    st.Page(terminal.page, title="Terminals", icon=":material/terminal:", url_path="terminals"),
]
nav = st.navigation(pages)

with st.sidebar:
    st.markdown("### PM Console")
    c = services.container()
    st.markdown(f"Container {ui.badge(c['status'] == 'running', c['status'], c['status'])}")
    if c["status"] == "running":
        pol = services.policy_status()
        s = sim.status()
        st.markdown(f"Policy {ui.badge(pol['running'], 'ready' if pol['ready'] else 'loading')}")
        st.markdown(f"Sim {ui.badge(s is not None, s['state'] if s else '')}")
    g = services.gpu()
    if g:
        st.caption(f"GPU {g['used_gb']:.0f}/{g['total_gb']:.0f} GB · {g['util']}%")
    st.caption(f"{C.CONTAINER} · gpu-host")

nav.run()
