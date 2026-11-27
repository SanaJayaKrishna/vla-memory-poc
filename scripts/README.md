# scripts/

| Script | What it did |
|---|---|
| `b1k_relay.py` | Relayed the human demonstrations of the five point-1 tasks to the workstation, which could not reach Hugging Face. Source: the BEHAVIOR-2025 challenge demos (`behavior-1k/2025-challenge-demos`), tasks 0, 34, 35, 37 and 38 (turning_on_radio, hanging_pictures, attach_a_camera_to_a_tripod, clean_a_trumpet, spraying_for_bugs): parquet files, the three RGB streams, annotations and metadata, about 22 GB. |

`b1k_relay.py` runs on a second computer that has internet access and SSH access to the workstation (host alias
`gpu-host` in the script; target folder `REMOTE`). It downloads one task at a time, streams it over SSH with tar,
checks the file count on the far side and deletes the local copy. Re-running skips files already on the
workstation. The demos are only needed for the training script (`console/container/train_poc5.py`), which was
prepared but not run.
