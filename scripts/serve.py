"""Serve demo/ locally and answer its depth requests with the network.

    python scripts/serve.py [PORT] [WEIGHTS]

POST /depth?w=640&h=352 takes RGBA bytes and returns depth in metres as 32-bit floats.
Depths are negative where the left and right predictions disagree by more than 15%.
POST /pair saves a stereo pair rendered by collect.html.
"""
import os
import re
import sys
import threading
import urllib.parse
from http.server import SimpleHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path


ROOT = Path(__file__).resolve().parents[1]
WEIGHTS = ROOT / (sys.argv[2] if len(sys.argv) > 2 else "weights/toronto.pt")
SCALE = 0.80                                                   # corrects the depth for the smaller picture the page sends
FOCAL, BASELINE = 0.58, 0.532                                  # the training cameras: focal length / width, metres apart


class Network:
    """Loaded on the first request. One image at a time."""
    net, lock = None, threading.Lock()

    @classmethod
    def depth(cls, data, width, height):
        import numpy as np
        import torch
        sys.path.insert(0, str(ROOT))
        from depth.losses import warp
        from depth.net import DemoNet, Dinov2Encoder
        from depth.train import DEVICE
        with cls.lock, torch.inference_mode():
            if cls.net is None:
                cls.net = DemoNet(Dinov2Encoder(ROOT / "weights/dinov2_vits14_pretrain.pth", tune=4, stride=8)).to(DEVICE).eval()
                cls.net.load_state_dict(torch.load(WEIGHTS, map_location=DEVICE, weights_only=True), strict=False)
                cls.net.half()
            x = torch.from_numpy(np.frombuffer(data, np.uint8).reshape(height, width, 4)[..., :3].copy()).to(DEVICE)
            left, right = cls.net(x.permute(2, 0, 1)[None].half() / 255)[0]
            left, right = left.float(), right.float()
            unsure = (warp(right, -left)[0] - left).abs() > 0.15 * left
            depth = SCALE * FOCAL * BASELINE / left.clamp(min=1e-5)
            return torch.where(unsure, -depth, depth)[0, 0].float().cpu().numpy().astype("<f4").tobytes()


def save_pair(data, split, n, width, height):
    """A rendered pair from collect.html: left over right as a PNG, and for test pairs the exact depth."""
    import cv2
    import numpy as np
    folder = ROOT / "runs/toronto" / split
    folder.mkdir(parents=True, exist_ok=True)
    size = 2 * height * width * 4
    pair = np.frombuffer(data[:size], np.uint8).reshape(2 * height, width, 4)
    cv2.imwrite(str(folder / f"{n:05d}.png"), pair[..., 2::-1])
    if len(data) > size:
        np.save(folder / f"{n:05d}.npy", np.frombuffer(data[size:], "<f4").reshape(height, width))
    return b""


class Handler(SimpleHTTPRequestHandler):
    def do_POST(self):
        url = urllib.parse.urlparse(self.path)
        data = self.rfile.read(int(self.headers.get("Content-Length", 0)))
        query = dict(urllib.parse.parse_qsl(url.query))
        if url.path == "/depth":
            reply = Network.depth(data, int(query["w"]), int(query["h"]))
        elif url.path == "/pair" and query["split"] in ("train", "test"):
            reply = save_pair(data, query["split"], int(query["n"]), int(query["w"]), int(query["h"]))
        else:
            return self.send_error(404)
        self.left = None
        self.send_response(200)
        self.send_header("Content-Type", "application/octet-stream")
        self.send_header("Content-Length", str(len(reply)))
        self.end_headers()
        self.wfile.write(reply)

    def log_message(self, *_):
        pass

    def send_head(self):
        self.left, path = None, self.translate_path(self.path)
        span = re.fullmatch(r"bytes=(\d+)-(\d*)", self.headers.get("Range", ""))
        if not span or not os.path.isfile(path):
            return super().send_head()
        size, start = os.path.getsize(path), int(span[1])
        end = min(int(span[2] or size - 1), size - 1)
        if start > end:
            self.send_error(416)
            return None
        self.send_response(206)
        self.send_header("Content-Type", self.guess_type(path))
        self.send_header("Content-Range", f"bytes {start}-{end}/{size}")
        self.send_header("Content-Length", str(end - start + 1))
        self.end_headers()
        file, self.left = open(path, "rb"), end - start + 1
        file.seek(start)
        return file

    def copyfile(self, source, target):
        if self.left is None:
            return super().copyfile(source, target)
        try:
            while self.left and (data := source.read(min(65536, self.left))):
                target.write(data)
                self.left -= len(data)
        except (BrokenPipeError, ConnectionResetError):
            pass

    def end_headers(self):
        self.send_header("Accept-Ranges", "bytes")
        self.send_header("Cache-Control", "no-cache")
        super().end_headers()


if __name__ == "__main__":
    os.chdir(ROOT / "demo")
    ThreadingHTTPServer(("127.0.0.1", int(sys.argv[1]) if len(sys.argv) > 1 else 8484), Handler).serve_forever()
