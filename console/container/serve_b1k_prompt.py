"""openpi's scripts/b1k/serve_b1k.py, but the command (prompt) can come with each request.

Runs inside the container with openpi's uv environment:

    cd /workspace/code/openpi && XLA_PYTHON_CLIENT_MEM_FRACTION=0.35 uv run python \
        /workspace/code/poc/console/serve_b1k_prompt.py --robot poc/R1Pro --task b1k/turning_on_radio \
        --repo-id turning_on_radio --policy.config pi05_b1k --policy.dir <checkpoint> --port 8000

Identical to serve_b1k.py (same checkpoint loading, norm stats, B1KPolicyWrapper, websocket server)
except that the wrapper reads an optional ``"prompt"`` key from the observation. When the prompt
changes, the wrapper resets its action buffer so the next action is planned for the new command.
Requests without a ``"prompt"`` key keep the --task prompt, so the official evaluator works unchanged.
"""

import dataclasses
import logging
import socket

import tyro

from openpi.configs.tasks import TASK_REGISTRY
from openpi.policies import policy_config as _policy_config
from openpi.serving import websocket_b1k_server
from openpi.shared.eval_b1k_wrapper import B1KPolicyWrapper
from openpi.training import config as _config


class PromptB1KPolicyWrapper(B1KPolicyWrapper):
    def act(self, input_obs):
        prompt = input_obs.pop("prompt", None)
        if isinstance(prompt, bytes):
            prompt = prompt.decode()
        if isinstance(prompt, str) and prompt.strip() and prompt.strip() != self.text_prompt:
            logging.info("Prompt changed: %r -> %r", self.text_prompt, prompt.strip())
            self.text_prompt = prompt.strip()
            self.reset()  # drop the action chunk planned for the previous command
        return super().act(input_obs)


@dataclasses.dataclass
class Checkpoint:
    config: str
    dir: str


@dataclasses.dataclass
class Args:
    robot: str
    task: str
    policy: Checkpoint
    repo_id: str | None = None
    control_mode: str = "receding_horizon"
    action_horizon: int = 16
    port: int = 8000


def main(args: Args) -> None:
    task_bucket, task_name = args.task.split("/")
    task_prompt = TASK_REGISTRY[task_bucket][task_name]
    logging.info(f"Using robot: {args.robot}, default prompt: {task_prompt} (requests may override it)")

    config = _config.get_config(args.policy.config)
    norm_stats_repo_id = args.repo_id or args.task
    logging.info("Using norm stats for repo: %s", norm_stats_repo_id)
    config = dataclasses.replace(
        config, data=dataclasses.replace(config.data, repo_id=norm_stats_repo_id, robot_config_name=args.robot)
    )
    policy = _policy_config.create_trained_policy(config, args.policy.dir, default_prompt=task_prompt)
    policy_metadata = policy.metadata
    policy = PromptB1KPolicyWrapper(
        policy=policy,
        robot=args.robot,
        text_prompt=task_prompt,
        control_mode=args.control_mode,
        action_horizon=args.action_horizon,
        max_len=config.model.action_horizon,
    )
    logging.info("Creating server (host: %s, ip: %s)", socket.gethostname(), socket.gethostbyname(socket.gethostname()))
    server = websocket_b1k_server.WebsocketPolicyServer(
        policy=policy, host="0.0.0.0", port=args.port, metadata=policy_metadata
    )
    server.serve_forever()


if __name__ == "__main__":
    logging.basicConfig(level=logging.INFO, force=True)
    main(tyro.cli(Args))
