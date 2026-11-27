"""CLIP embedding service for the picture memory (M3, point 3). Runs in the openpi venv (torch 2.7.1+cu128, the only torch here with Blackwell sm_120 kernels; transformers 5):

    /workspace/code/openpi/.venv/bin/python -u clip_server.py \
        --model /workspace/data/models/clip-vit-large-patch14 --port 8610

CLIP (openai/clip-vit-large-patch14, 428M parameters) only scores how well a picture matches a text; it generates
nothing. The sim server's ClipMemory sends head-camera frames and, at C#3, the query text.

    POST /image   JPEG bytes            -> {"k": 6, "d": 768, "emb": base64 float16 (k x d)}
                  crops: full image, centre half, four quadrants (small objects score better in a crop)
    POST /text    {"texts": [str, ...]} -> {"k": n, "d": 768, "emb": base64 float16 (n x d)}
    GET  /health                        -> {"ok": true, "model": ..., "device": ...}
Embeddings are L2-normalised, so a dot product is the cosine similarity.
"""

import argparse
import base64
import io
import json
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer

import numpy as np
import torch
from PIL import Image
from transformers import CLIPModel, CLIPProcessor

LOCK = threading.Lock()
MODEL = PROC = DEVICE = None
NAME = ""


def crops(img):
    w, h = img.size
    out = [img, img.crop((w // 4, h // 4, 3 * w // 4, 3 * h // 4))]
    for x0, y0 in ((0, 0), (w // 2, 0), (0, h // 2), (w // 2, h // 2)):
        out.append(img.crop((x0, y0, x0 + w // 2, y0 + h // 2)))
    return out


def pack(t):
    if not torch.is_tensor(t):  # transformers 5 returns an output object
        t = next(getattr(t, k) for k in ("image_embeds", "text_embeds", "pooler_output") if getattr(t, k, None) is not None)
    a = torch.nn.functional.normalize(t.float(), dim=-1).cpu().numpy().astype(np.float16)
    return {"k": int(a.shape[0]), "d": int(a.shape[1]), "emb": base64.b64encode(a.tobytes()).decode()}


@torch.no_grad()
def embed_image(jpeg):
    img = Image.open(io.BytesIO(jpeg)).convert("RGB")
    batch = PROC(images=crops(img), return_tensors="pt").to(DEVICE)
    with LOCK:
        return pack(MODEL.get_image_features(pixel_values=batch["pixel_values"].to(MODEL.dtype)))


@torch.no_grad()
def embed_text(texts):
    batch = PROC(text=list(texts), return_tensors="pt", padding=True).to(DEVICE)
    with LOCK:
        return pack(MODEL.get_text_features(input_ids=batch["input_ids"], attention_mask=batch["attention_mask"]))


class Handler(BaseHTTPRequestHandler):
    def log_message(self, fmt, *args):
        pass

    def _json(self, code, payload):
        body = json.dumps(payload).encode()
        self.send_response(code)
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def do_GET(self):
        if self.path.startswith("/health"):
            return self._json(200, {"ok": True, "model": NAME, "device": str(DEVICE)})
        self._json(404, {"error": "unknown path"})

    def do_POST(self):
        n = int(self.headers.get("Content-Length") or 0)
        data = self.rfile.read(n) if n else b""
        try:
            if self.path == "/image":
                return self._json(200, embed_image(data))
            if self.path == "/text":
                return self._json(200, embed_text(json.loads(data)["texts"]))
        except Exception as e:
            return self._json(500, {"error": repr(e)})
        self._json(404, {"error": "unknown path"})


def main():
    global MODEL, PROC, DEVICE, NAME
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", default="/workspace/data/models/clip-vit-large-patch14")
    ap.add_argument("--host", default="127.0.0.1")
    ap.add_argument("--port", type=int, default=8610)
    args = ap.parse_args()
    DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    NAME = args.model
    dtype = torch.float16 if DEVICE.type == "cuda" else torch.float32
    try:
        MODEL = CLIPModel.from_pretrained(args.model, dtype=dtype)  # transformers 5
    except TypeError:
        MODEL = CLIPModel.from_pretrained(args.model, torch_dtype=dtype)
    MODEL = MODEL.to(DEVICE).eval()
    print(f">>> torch {torch.__version__}, CUDA archs {torch.cuda.get_arch_list()}", flush=True)
    PROC = CLIPProcessor.from_pretrained(args.model)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    print(f">>> CLIP server {args.model} on {DEVICE}, http://{args.host}:{args.port}", flush=True)
    server.serve_forever()


if __name__ == "__main__":
    main()
