"""Serve the Openpi Comet checkpoint (π0.5 trained on the 50 BEHAVIOR-2025 tasks) to BEHAVIOR main's evaluator.

Runs inside the container with openpi-comet's own venv, from the openpi-comet folder (its wrapper reads
scripts/task_mapping.json relative to the working directory):

    cd /workspace/code/openpi-comet && XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 .venv/bin/python \
        /workspace/code/poc/console/serve_comet_prompt.py --task-name turning_on_radio \
        --policy-config pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k \
        --policy-dir /workspace/checkpoints/openpi_comet/pi05-b1kpt50-cs32 --port 8000

Same model loading, norm stats and B1KPolicyWrapper (receding horizon, 32-step chunks) as Comet's
scripts/serve_b1k.py. Three differences, all needed to run it against BEHAVIOR `main`:

* Websocket server: the openpi BEHAVIOR fork's websocket_b1k_server.py (loaded from /workspace/code/openpi),
  which speaks the protocol of main's evaluator. Comet's script imports omnigibson.learning, which no longer
  exists in main and is not installed in the Comet venv.
* PROPRIOCEPTION_INDICES: Comet's b1k_policy.py imports it from omnigibson.learning. A stand-in module provides
  the table parsed from BEHAVIOR main's eval_utils.py (identical in main and v3.9.4).
* The command: an optional "prompt" key in each observation replaces the task prompt (the action queue is reset
  when it changes). Without it the --task-name prompt from task_mapping.json is used, so the official
  evaluator works unchanged.
"""

import argparse
import ast
import importlib.util
import logging
import socket
import sys
import types
from collections import OrderedDict

import numpy as np

BEHAVIOR_EVAL_UTILS = "/workspace/code/BEHAVIOR-1K/OmniGibson/omnigibson/eval/utils/eval_utils.py"
B1K_WS_SERVER = "/workspace/code/openpi/src/openpi/serving/websocket_b1k_server.py"


def _install_omnigibson_stub():
    """Provide omnigibson.learning.utils.eval_utils.PROPRIOCEPTION_INDICES without importing omnigibson."""
    tree = ast.parse(open(BEHAVIOR_EVAL_UTILS).read())
    node = next(
        n for n in tree.body
        if isinstance(n, ast.Assign) and any(getattr(t, "id", "") == "PROPRIOCEPTION_INDICES" for t in n.targets)
    )  # fmt: skip
    table = eval(compile(ast.Expression(node.value), BEHAVIOR_EVAL_UTILS, "eval"), {"np": np, "OrderedDict": OrderedDict})
    names = ["omnigibson", "omnigibson.learning", "omnigibson.learning.utils", "omnigibson.learning.utils.eval_utils"]
    for name in names:
        sys.modules.setdefault(name, types.ModuleType(name))
    sys.modules["omnigibson.learning.utils.eval_utils"].PROPRIOCEPTION_INDICES = table
    return table


def _load_ws_server():
    spec = importlib.util.spec_from_file_location("b1k_ws_server", B1K_WS_SERVER)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module.WebsocketPolicyServer


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--task-name", default="turning_on_radio", help="Default prompt when a request has none.")
    ap.add_argument("--policy-config", default="pi05_b1k-pt50_cs32_bs64_lr2.5e-5_step50k")
    ap.add_argument("--policy-dir", default="/workspace/checkpoints/openpi_comet/pi05-b1kpt50-cs32")
    ap.add_argument("--control-mode", default="receeding_horizon")  # sic: Comet's spelling
    ap.add_argument("--max-len", type=int, default=32, help="Actions executed per chunk (receding horizon).")
    ap.add_argument("--port", type=int, default=8000)
    args = ap.parse_args()

    table = _install_omnigibson_stub()
    logging.info("PROPRIOCEPTION_INDICES[R1Pro] from BEHAVIOR main: %s", list(table["R1Pro"]))

    from openpi.policies import policy_config as _policy_config
    from openpi.shared.eval_b1k_wrapper import B1KPolicyWrapper
    from openpi.training import config as _config

    class PromptCometWrapper(B1KPolicyWrapper):
        def act(self, input_obs):
            # BEHAVIOR main's BatchedEvaluator sends batched observations (leading env dimension of 1: proprio
            # (1, 61), images (1, H, W, C)); Comet's wrapper adds its own batch dimension, so drop this one.
            for k, v in list(input_obs.items()):
                if isinstance(v, np.ndarray) and v.ndim in (2, 4) and v.shape[0] == 1 and k.startswith("robot_r1::"):
                    input_obs[k] = v[0]
            prompt = input_obs.pop("prompt", None)
            if isinstance(prompt, bytes):
                prompt = prompt.decode()
            if isinstance(prompt, str) and prompt.strip() and prompt.strip() != self.task_prompt:
                logging.info("Prompt changed: %r -> %r", self.task_prompt, prompt.strip())
                self.task_prompt = prompt.strip()
                self.reset()  # drop the actions planned for the previous command
            return super().act(input_obs)

    config = _config.get_config(args.policy_config)
    policy = _policy_config.create_trained_policy(config, args.policy_dir)
    metadata = policy.metadata
    policy = PromptCometWrapper(
        policy, task_name=args.task_name, control_mode=args.control_mode, max_len=args.max_len
    )
    logging.info("Default prompt (%s): %s", args.task_name, policy.task_prompt)
    logging.info("Creating server (host: %s, ip: %s)", socket.gethostname(), socket.gethostbyname(socket.gethostname()))
    server = _load_ws_server()(policy=policy, host="0.0.0.0", port=args.port, metadata=metadata)
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main()
