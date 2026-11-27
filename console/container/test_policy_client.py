"""Send fake BEHAVIOR observations to a policy server and check the reply (shape, finite, timing).

    python test_policy_client.py --port 8001 [--prompt "Turn on the radio ..."]

Uses the same message format as BEHAVIOR main's evaluator (msgpack with numpy arrays, a metadata frame first,
{"reset": True} to reset). Run it with any Python that has msgpack, numpy and websockets (e.g. a policy venv).
"""

import argparse
import functools
import time

import msgpack
import numpy as np
from websockets.sync.client import connect


def pack_data(obj):
    if isinstance(obj, np.ndarray):
        return {b"__ndarray__": True, b"data": obj.tobytes(), b"dtype": obj.dtype.str, b"shape": obj.shape}
    if isinstance(obj, np.generic):
        return {b"__npgeneric__": True, b"data": obj.item(), b"dtype": obj.dtype.str}
    return obj


def unpack_data(obj):
    if b"__ndarray__" in obj:
        return np.ndarray(buffer=obj[b"data"], dtype=np.dtype(obj[b"dtype"]), shape=obj[b"shape"])
    if b"__npgeneric__" in obj:
        return np.dtype(obj[b"dtype"]).type(obj[b"data"])
    return obj


packb = functools.partial(msgpack.packb, default=pack_data)
unpackb = functools.partial(msgpack.unpackb, object_hook=unpack_data, strict_map_key=False)


def fake_obs(prompt=None, batched=True, rng=np.random.default_rng(0)):
    """Like BEHAVIOR main's BatchedEvaluator with num_envs=1: every array has a leading env dimension of 1."""
    b = (1,) if batched else ()
    obs = {"robot_r1::proprio": rng.normal(0, 0.1, b + (61,)).astype(np.float32)}
    for cam in ("zed_link", "left_realsense_link", "right_realsense_link"):
        obs[f"robot_r1::robot_r1:{cam}:Camera:0::rgb"] = rng.integers(0, 255, b + (224, 224, 4), dtype=np.uint8)
    if prompt:
        obs["prompt"] = prompt
    return obs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--port", type=int, default=8001)
    ap.add_argument("--prompt", default=None)
    ap.add_argument("--steps", type=int, default=3)
    ap.add_argument("--unbatched", action="store_true", help="send arrays without the leading env dimension")
    args = ap.parse_args()
    with connect(f"ws://127.0.0.1:{args.port}", max_size=None, compression=None, open_timeout=30) as ws:
        meta = unpackb(ws.recv())
        print("metadata keys:", list(meta) if isinstance(meta, dict) else type(meta))
        ws.send(packb({"reset": True}))
        for i in range(args.steps):
            t0 = time.time()
            ws.send(packb(fake_obs(args.prompt, batched=not args.unbatched)))
            reply = unpackb(ws.recv(timeout=600))
            action = np.asarray(reply["action"])
            print(f"step {i}: action shape {action.shape}, finite {bool(np.isfinite(action).all())}, "
                  f"range [{action.min():.3f}, {action.max():.3f}], {time.time() - t0:.2f} s, "
                  f"server {reply.get('server_timing')}")  # fmt: skip


if __name__ == "__main__":
    main()
