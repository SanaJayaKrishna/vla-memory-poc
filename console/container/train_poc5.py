"""Fine-tune Comet pt50 on the five point-1 tasks (POC). Runs openpi-comet's own scripts/train.py with a config
derived from Comet's single-task SFT recipe (pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft): start from the pt50
weights, keep pt50's normalisation stats, low learning rate. Only the task list, the data path, the batch size and
the step count change (one GPU instead of Comet's eight).

Inside the container, from the openpi-comet folder (its .venv):
    cd /workspace/code/openpi-comet
    JAX_PLATFORMS=cpu .venv/bin/python /workspace/code/poc/train_poc5.py --check-data --tasks turning_on_radio
    XLA_PYTHON_CLIENT_MEM_FRACTION=0.95 .venv/bin/python /workspace/code/poc/train_poc5.py --exp poc5_v1
Checkpoints go to /workspace/outputs/train/pi05_b1k-poc5_sft/<exp>/<step>/.
"""

import argparse
import dataclasses
import importlib.util
import sys
import time

# Comet's data loader and b1k_policy.py import omnigibson.learning.utils (BEHAVIOR v3.7.2, removed later); the Comet
# venv has no OmniGibson. og_shim holds the unmodified v3.7.2 helper files plus stubs (see og_shim/README.md). Its
# PROPRIOCEPTION_INDICES index the demos' 256-dim state, which is what training reads.
OG_SHIM = "/workspace/code/poc/og_shim"


def _install_omnigibson_stub():
    if OG_SHIM not in sys.path:
        sys.path.insert(0, OG_SHIM)


TASKS = ["turning_on_radio", "hanging_pictures", "attach_a_camera_to_a_tripod", "clean_a_trumpet", "spraying_for_bugs"]
DATA = "/workspace/data/behavior/2025-challenge-demos"
CKPT = "/workspace/checkpoints/openpi_comet/pi05-b1kpt50-cs32"
TRAIN_PY = "/workspace/code/openpi-comet/scripts/train.py"
OUT = "/workspace/outputs/train"


def build(args):
    _install_omnigibson_stub()
    from openpi.training import config as C
    from openpi.training import weight_loaders

    base = C.get_config("pi05_b1k-turning_on_radio_lr2.5e-6_step20k_sft")
    data = dataclasses.replace(
        base.data,
        assets=C.AssetsConfig(assets_dir=f"{CKPT}/assets", asset_id="behavior-1k/2025-challenge-demos"),
        base_config=dataclasses.replace(base.data.base_config, behavior_dataset_root=DATA, tasks=list(args.tasks)),
    )
    return dataclasses.replace(
        base,
        name="pi05_b1k-poc5_sft",
        exp_name=args.exp,
        data=data,
        weight_loader=weight_loaders.CheckpointWeightLoader(f"{CKPT}/params"),
        num_train_steps=args.steps,
        lr_schedule=dataclasses.replace(base.lr_schedule, peak_lr=args.lr, decay_steps=args.steps),
        batch_size=args.batch,
        num_workers=args.workers,
        checkpoint_base_dir=OUT,
        assets_base_dir=f"{OUT}/assets",
        save_interval=args.save,
        keep_period=args.save,
        log_interval=args.log,
        wandb_enabled=False,
        overwrite=args.overwrite,
        resume=args.resume,
    )


def check_data(cfg):
    """Build the dataset on the CPU and read a few samples: proves the relayed files, metadata and norm stats load."""
    from openpi.training import data_loader as D

    t0 = time.time()
    data_cfg = cfg.data.create(cfg.assets_dirs, cfg.model)
    print("norm stats keys:", sorted((data_cfg.norm_stats or {}).keys()))
    ds = D.create_behavior_dataset(data_cfg, cfg.model.action_horizon)
    print(f"dataset: {len(ds)} samples ({time.time() - t0:.0f} s to index)")
    for i in range(3):
        item = ds[i]
        print(i, {k: getattr(v, "shape", v if isinstance(v, str) else type(v).__name__) for k, v in item.items()})


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--exp", default="poc5_v1")
    ap.add_argument("--tasks", nargs="+", default=TASKS)
    ap.add_argument("--steps", type=int, default=15_000)
    ap.add_argument("--batch", type=int, default=32)
    ap.add_argument("--lr", type=float, default=2.5e-6)
    ap.add_argument("--save", type=int, default=2_500)
    ap.add_argument("--log", type=int, default=50)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--overwrite", action="store_true")
    ap.add_argument("--resume", action="store_true")
    ap.add_argument("--check-data", action="store_true")
    args = ap.parse_args()
    cfg = build(args)
    print(f"config {cfg.name}/{cfg.exp_name}: tasks {list(args.tasks)}, {cfg.num_train_steps} steps, batch {cfg.batch_size}, "
          f"lr {args.lr}, from {CKPT}, checkpoints in {cfg.checkpoint_dir}")
    if args.check_data:
        return check_data(cfg)
    spec = importlib.util.spec_from_file_location("openpi_train", TRAIN_PY)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    mod.main(cfg)


if __name__ == "__main__":
    main()
