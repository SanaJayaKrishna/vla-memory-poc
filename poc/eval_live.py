"""Run BEHAVIOR's evaluator (omnigibson.eval.eval) with a live WebRTC stream.

Isaac Sim 6.0.1 streams its app window with omni.kit.livestream.app, which pulls in the WebRTC
server (omni.kit.livestream.webrtc). The window is only drawn when the UI is not hidden, but Isaac
Sim hides it whenever it runs headless. So this wrapper (1) starts Isaac Sim with hide_ui=False,
(2) enables omni.kit.livestream.app once Isaac Sim is up, and (3) keeps the viewer camera, which
eval.py turns off in headless mode. This matches Isaac Sim's own isaacsim.exp.full.streaming.kit.
Robot observations, actions and results are unchanged.
Usage: the same arguments as `python -m omnigibson.eval.eval`.
"""
import os
import runpy

os.environ["OMNIGIBSON_KEEP_VIEWER_CAMERA"] = "1"

import omnigibson.render_backends.kit_backend as kit_backend

_launch_kit_app = kit_backend.launch_kit_app


def launch_kit_app_with_stream():
    os.environ["OMNI_KIT_ACCEPT_EULA"] = "YES"  # OmniGibson sets this too, right before importing isaacsim
    import isaacsim

    simulation_app = isaacsim.SimulationApp

    def simulation_app_with_ui(launch_config=None, experience=""):
        launch_config = dict(launch_config or {})
        launch_config["hide_ui"] = False  # still headless (no local window), but draw the UI so it can be streamed
        return simulation_app(launch_config, experience=experience)

    isaacsim.SimulationApp = simulation_app_with_ui
    try:
        app = _launch_kit_app()
    finally:
        isaacsim.SimulationApp = simulation_app

    from isaacsim.core.utils.extensions import enable_extension

    ok = enable_extension("omni.kit.livestream.app")  # defaults: signal 49100/TCP, media 47998/UDP, webrtc
    print(f">>> Livestream (omni.kit.livestream.app) enabled: {ok}. Connect the WebRTC Streaming Client to gpu-host's IP.", flush=True)
    return app


kit_backend.launch_kit_app = launch_kit_app_with_stream
runpy.run_module("omnigibson.eval.eval", run_name="__main__", alter_sys=True)
