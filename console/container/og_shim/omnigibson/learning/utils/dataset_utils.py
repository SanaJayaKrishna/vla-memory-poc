"""Stub: only the two names lerobot_utils / obs_utils import."""
import os


def makedirs_with_mode(path, mode=0o2775):
    os.makedirs(path, mode=mode, exist_ok=True)


def get_credentials(*args, **kwargs):
    raise NotImplementedError("og_shim: Google credentials are not used for training")
