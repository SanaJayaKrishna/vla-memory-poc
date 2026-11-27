# persistent_memory: OS layer only. Conda, Isaac Sim, BEHAVIOR, openpi and data live in mounted volumes.
FROM nvidia/cuda:12.8.1-devel-ubuntu22.04
ENV DEBIAN_FRONTEND=noninteractive

RUN apt-get update && apt-get install -y --no-install-recommends \
      git git-lfs wget curl ca-certificates rsync unzip bzip2 less nano vim tmux htop iproute2 \
      build-essential cmake pkg-config \
      libvulkan1 vulkan-tools mesa-utils libgl1 libegl1 libglu1-mesa libglib2.0-0 \
      libsm6 libice6 libxt6 libx11-6 libxext6 libxrender1 libxrandr2 libxinerama1 libxcursor1 \
      libxi6 libxtst6 libxmu6 libxkbcommon0 libxkbcommon-x11-0 libnss3 libdbus-1-3 libatomic1 \
      ffmpeg \
 && rm -rf /var/lib/apt/lists/* \
 && git lfs install --system

# Vulkan / EGL driver manifests so Isaac Sim's RTX renderer finds the NVIDIA driver inside the container
RUN mkdir -p /etc/vulkan/icd.d /usr/share/glvnd/egl_vendor.d \
 && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libGLX_nvidia.so.0","api_version":"1.3.194"}}' \
      > /etc/vulkan/icd.d/nvidia_icd.json \
 && echo '{"file_format_version":"1.0.0","ICD":{"library_path":"libEGL_nvidia.so.0"}}' \
      > /usr/share/glvnd/egl_vendor.d/10_nvidia.json

ENV NVIDIA_VISIBLE_DEVICES=all \
    NVIDIA_DRIVER_CAPABILITIES=all \
    VK_ICD_FILENAMES=/etc/vulkan/icd.d/nvidia_icd.json \
    VK_DRIVER_FILES=/etc/vulkan/icd.d/nvidia_icd.json \
    OMNIGIBSON_DATA_PATH=/workspace/data/behavior \
    HF_HOME=/root/.cache/huggingface \
    OPENPI_DATA_HOME=/root/.cache/openpi \
    OMNIGIBSON_HEADLESS=1

WORKDIR /workspace
CMD ["sleep", "infinity"]
