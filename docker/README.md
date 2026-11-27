# docker/

| File | Use |
|---|---|
| `Dockerfile` | The base image `persistent_memory:base`: OS layer only (CUDA 12.8.1 devel, Ubuntu 22.04, graphics libraries, ffmpeg). Conda, Isaac Sim, BEHAVIOR-1K, openpi, data and checkpoints are installed into mounted host folders. Build: `docker build -t persistent_memory:base docker/` |
| `build_image.sh` | Builds a self-contained image from a finished setup: one temporary container per component with the host folders mounted read-only, committed as one layer each (at most ~9 GB). Data, checkpoints, outputs and caches are left out. |
| `test_image.sh` | Checks a built image before pushing: copy check (T0), the three Python environments see the GPU (T1–T3), Isaac Sim launches (T4). |
| `run_all.sh` | Build, then test only if the build succeeded. |
| `push_image.sh` | Pushes to a private Docker Hub repository after the tests passed; refuses if the repository is publicly visible. |

The full image contains NVIDIA Isaac Sim, which the NVIDIA Omniverse License Agreement does not allow to be redistributed publicly. Keep images built with these scripts private. Step-by-step setup: https://sanajayakrishna.github.io/vla-memory-poc/container.html
