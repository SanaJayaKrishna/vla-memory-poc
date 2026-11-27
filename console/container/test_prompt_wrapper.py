"""Offline check of PromptB1KPolicyWrapper with a fake model (no checkpoint, no GPU).

Run inside the container:
    cd /workspace/code/openpi && JAX_PLATFORMS=cpu .venv/bin/python /workspace/code/poc/console/test_prompt_wrapper.py
"""
import os
import sys

import numpy as np

sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))
from serve_b1k_prompt import PromptB1KPolicyWrapper  # noqa: E402


class FakePolicy:
    def __init__(self):
        self.prompts = []

    def infer(self, obs):
        self.prompts.append(obs["prompt"])
        return {"actions": np.full((32, 23), len(self.prompts), dtype=np.float32)}

    def reset(self):
        pass


def obs(prompt=None):
    o = {"robot_r1::proprio": np.zeros(61, dtype=np.float32)}
    for cam in ("zed_link", "left_realsense_link", "right_realsense_link"):
        o[f"robot_r1::robot_r1:{cam}:Camera:0::rgb"] = np.zeros((224, 224, 3), dtype=np.uint8)
    if prompt is not None:
        o["prompt"] = prompt
    return o


fake = FakePolicy()
w = PromptB1KPolicyWrapper(fake, robot="poc/R1Pro", text_prompt="DEFAULT", control_mode="receding_horizon",
                           action_horizon=16, max_len=32)
for _ in range(5):
    w.act(obs())                      # no prompt key -> default prompt, one inference
for _ in range(3):
    w.act(obs("Go to the kitchen."))  # prompt change -> reset + immediate new inference
for _ in range(20):
    w.act(obs("Go to the kitchen."))  # same prompt -> replans every 16 steps only
print("prompts seen by the model:", fake.prompts)
assert fake.prompts[0] == "DEFAULT"
assert fake.prompts[1] == "Go to the kitchen.", "prompt change must trigger an immediate new inference"
assert all(p == "Go to the kitchen." for p in fake.prompts[1:])
assert len(fake.prompts) == 3, f"expected 3 inferences (default, change, one replan), got {len(fake.prompts)}"
print("PromptB1KPolicyWrapper OK")
