"""Relay the BEHAVIOR-2025 demos for the five point-1 tasks from Hugging Face to gpu-host.

gpu-host cannot reach huggingface.co, so: download one task at a time to this PC, stream it over ssh (tar),
check the file count on the far side, delete the local copy. Re-running skips files already on gpu-host.

    python b1k_relay.py
"""

import json
import subprocess
import sys
import time
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

REPO = "behavior-1k/2025-challenge-demos"
API = f"https://huggingface.co/api/datasets/{REPO}/tree/main/"
RES = f"https://huggingface.co/datasets/{REPO}/resolve/main/"
TASKS = [0, 34, 35, 37, 38]  # turning_on_radio, hanging_pictures, attach_a_camera_to_a_tripod, clean_a_trumpet, spraying_for_bugs
STREAMS = ["observation.images.rgb.head", "observation.images.rgb.left_wrist", "observation.images.rgb.right_wrist"]
META = ["meta/info.json", "meta/tasks.jsonl", "meta/episodes.jsonl", "meta/episodes_stats.jsonl"]
LOCAL = Path(__file__).resolve().parent / "b1k_relay"
REMOTE = "/home/jk/docker/persistent_memory/workspace/data/behavior/2025-challenge-demos"


def log(msg):
    print(time.strftime("%H:%M:%S ") + msg, flush=True)


def get(url, timeout=120):
    for attempt in range(8):
        try:
            return urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "b1k-relay"}), timeout=timeout)
        except Exception as e:  # rate limit, reset, timeout
            wait = 60 if "429" in str(e) else 5 * (attempt + 1)
            log(f"retry {attempt + 1} in {wait}s: {url.split('/main/')[-1]}: {e}")
            time.sleep(wait)
    raise RuntimeError(f"giving up on {url}")


def listing(folder):
    return [(e["path"], e.get("size", 0)) for e in json.load(get(API + folder)) if e["type"] == "file"]


def fetch(path, size):
    dst = LOCAL / path
    if dst.exists() and dst.stat().st_size == size:
        return size
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_suffix(dst.suffix + ".part")
    with get(RES + path, timeout=300) as r, open(tmp, "wb") as f:
        while chunk := r.read(1 << 20):
            f.write(chunk)
    if size and tmp.stat().st_size != size:
        tmp.unlink()
        raise RuntimeError(f"size mismatch {path}")
    tmp.replace(dst)
    return size


def remote_sizes(prefix):
    out = subprocess.run(["ssh", "gpu-host", f"cd {REMOTE} 2>/dev/null && find {prefix} -type f -printf '%P %s\\n' 2>/dev/null"],
                         capture_output=True, text=True).stdout
    return {f"{prefix}/{line.split()[0]}": int(line.split()[1]) for line in out.splitlines() if line.strip()}


def push(paths):
    """tar the given relative paths over ssh into REMOTE, then delete them locally."""
    subprocess.run(["ssh", "gpu-host", f"mkdir -p {REMOTE}"], check=True)
    lst = LOCAL / "_push.txt"
    lst.write_text("\n".join(paths) + "\n")
    tar = subprocess.Popen(["tar", "-cf", "-", "-C", str(LOCAL).replace("\\", "/"), "-T", str(lst).replace("\\", "/")],
                           stdout=subprocess.PIPE)
    ssh = subprocess.run(["ssh", "gpu-host", f"tar -xf - -C {REMOTE}"], stdin=tar.stdout)
    tar.stdout.close()
    if tar.wait() != 0 or ssh.returncode != 0:
        raise RuntimeError("tar/ssh push failed")
    for p in paths:
        (LOCAL / p).unlink()


def relay(files, label):
    have = {}
    for prefix in sorted({p.rsplit("/", 1)[0] for p, _ in files}):
        have.update(remote_sizes(prefix))
    todo = [(p, s) for p, s in files if have.get(p) != s]
    total = sum(s for _, s in todo)
    log(f"{label}: {len(files)} files, {len(todo)} to fetch ({total / 1e9:.2f} GB)")
    if not todo:
        return
    t0 = time.time()
    for attempt in range(6):  # curl -Z keeps connections open (one TLS handshake per host, not per file)
        missing = [(p, s) for p, s in todo if not ((LOCAL / p).exists() and (LOCAL / p).stat().st_size == s)]
        if not missing:
            break
        cfg = LOCAL / "_curl.cfg"
        cfg.write_text("".join(f'url = "{RES}{p}"\noutput = "{(LOCAL / p).as_posix()}"\n' for p, _ in missing))
        subprocess.run(["curl", "-sS", "-L", "-Z", "--parallel-max", "4", "--create-dirs", "--retry", "10",
                        "--retry-all-errors", "--retry-delay", "3", "--connect-timeout", "30", "-K", str(cfg)])
        got = sum(s for p, s in todo if (LOCAL / p).exists() and (LOCAL / p).stat().st_size == s)
        log(f"  {label}: pass {attempt + 1}, {got / 1e9:.2f}/{total / 1e9:.2f} GB, {got / 1e6 / (time.time() - t0):.1f} MB/s")
    if any(not ((LOCAL / p).exists() and (LOCAL / p).stat().st_size == s) for p, s in todo):
        raise RuntimeError(f"{label}: files still missing after 6 curl passes")
    push([p for p, _ in todo])
    have = {}
    for prefix in sorted({p.rsplit("/", 1)[0] for p, _ in files}):
        have.update(remote_sizes(prefix))
    bad = [p for p, s in files if have.get(p) != s]
    if bad:
        raise RuntimeError(f"{label}: {len(bad)} files missing on gpu-host after push, e.g. {bad[:3]}")
    log(f"{label}: on gpu-host, verified ({(time.time() - t0) / 60:.1f} min)")


def main():
    LOCAL.mkdir(exist_ok=True)
    meta = [(p, s) for p, s in listing("meta") if p in META]
    relay(meta, "meta")
    for t in TASKS:
        tk = f"task-{t:04d}"
        files = listing(f"data/{tk}") + listing(f"annotations/{tk}") + listing(f"meta/episodes/{tk}")
        for s in STREAMS:
            files += listing(f"videos/{tk}/{s}")
        relay(files, tk)
    log("all five tasks relayed")


if __name__ == "__main__":
    sys.exit(main())
