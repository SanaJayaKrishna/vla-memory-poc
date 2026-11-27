"""Run host commands and `docker exec` into the container. Every action is logged with its exact command,
so the console shows what it ran (System page -> Command log)."""

import shlex
import subprocess
import time

import streamlit as st

from . import config as C


def _record(cmd_str, rc, out):
    log = st.session_state.setdefault("cmd_log", [])
    log.append({"time": time.strftime("%H:%M:%S"), "cmd": cmd_str, "rc": rc, "out": (out or "")[-3000:]})
    del log[:-60]
    st.session_state["last_cmd"] = log[-1]


def run(argv, timeout=60, log=True):
    """Run a command on the host. Returns (returncode, combined output)."""
    cmd_str = shlex.join(argv)
    try:
        p = subprocess.run(argv, capture_output=True, text=True, timeout=timeout)
        rc, out = p.returncode, (p.stdout + p.stderr).strip()
    except subprocess.TimeoutExpired:
        rc, out = -1, f"timed out after {timeout} s"
    except FileNotFoundError as e:
        rc, out = -1, str(e)
    if log:
        _record(cmd_str, rc, out)
    return rc, out


def dexec(script, detach=False, timeout=60, log=True):
    """Run a bash script inside the container (docker exec [-d] <container> bash -lc <script>)."""
    argv = ["docker", "exec", *(["-d"] if detach else []), C.CONTAINER, "bash", "-lc", script]
    return run(argv, timeout=timeout, log=log)


def tail(path, n=80):
    """Last @n lines of a host file (the container's outputs are world-readable)."""
    try:
        with open(path, "rb") as f:
            f.seek(0, 2)
            size = f.tell()
            f.seek(max(0, size - 200_000))
            lines = f.read().decode(errors="replace").splitlines()[-n:]
        return "\n".join(_strip_ansi(line) for line in lines)
    except OSError as e:
        return f"({e})"


def _strip_ansi(s):
    import re

    return re.sub(r"\x1b\[[0-9;]*[A-Za-z]", "", s)
