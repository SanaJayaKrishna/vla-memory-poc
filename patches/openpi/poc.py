"""POC: openpi's R1Pro config with the robot name BEHAVIOR's evaluator uses ("robot_r1").

The official b1k/R1Pro entry expects observation keys "robot::...", but the evaluator sends
"robot_r1::...". Everything else (cameras, state indices, action layout) is unchanged.
"""
import dataclasses

from .b1k import R1Pro
from .base_config import register_robot

register_robot(
    "poc/R1Pro",
    dataclasses.replace(
        R1Pro,
        name="robot_r1",
        observations={
            key: dataclasses.replace(cfg, obs_key=cfg.obs_key.replace("robot::robot:", "robot_r1::robot_r1:"))
            for key, cfg in R1Pro.observations.items()
        },
    ),
)
