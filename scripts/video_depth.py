"""Run the network on every frame of a video.

    python scripts/video_depth.py runs/sf/clip.mp4 weights/toronto.pt runs/sf

Writes depth.npz: disparity as a share of the width, N x 176 x 320, and preview.mp4 with the depth laid over the video.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth.net import DemoNet, Dinov2Encoder
from depth.train import DEVICE

SIZE, KEEP = (640, 352), (320, 176)
FOCAL, BASELINE = 0.58, 0.532                    # the training cameras
NEAR, FAR = 6, 250                               # ends of the colour scale, metres
STOPS = np.array([[255, 226, 130], [255, 170, 51], [242, 72, 88], [150, 48, 172], [62, 46, 150]], np.float32)


def paint(depth, frame):
    """The frame in grey, lit by the colour of its depth."""
    f = np.clip(np.log(depth / NEAR) / np.log(FAR / NEAR), 0, 1) * 4
    table = np.stack([np.interp(np.linspace(0, 4, 256), range(5), STOPS[:, c]) for c in (2, 1, 0)], 1)
    grey = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[..., None] / 255
    return np.clip(table[(f * 63.75).astype(int)] * (0.1 + 1.25 * grey ** 1.5) + 41 * grey ** 2, 0, 255).astype(np.uint8)


if __name__ == "__main__":
    video, weights, out = cv2.VideoCapture(sys.argv[1]), sys.argv[2], Path(sys.argv[3])
    net = DemoNet(Dinov2Encoder(tune=4, stride=8)).to(DEVICE).eval()
    net.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True), strict=False)
    maps, film = [], None
    while True:
        ok, frame = video.read()
        if not ok:
            break
        x = torch.from_numpy(cv2.cvtColor(cv2.resize(frame, SIZE, interpolation=cv2.INTER_AREA), cv2.COLOR_BGR2RGB))
        with torch.inference_mode():
            d = net(x.permute(2, 0, 1)[None].to(DEVICE).float() / 255)[0][0][0, 0].cpu().numpy()
        maps.append(cv2.resize(d, KEEP, interpolation=cv2.INTER_AREA).astype(np.float16))
        h, w = frame.shape[:2]
        film = film or cv2.VideoWriter(str(out / "preview.mp4"), cv2.VideoWriter_fourcc(*"avc1"), video.get(cv2.CAP_PROP_FPS), (w, h))
        film.write(paint(FOCAL * BASELINE / np.maximum(cv2.resize(d, (w, h)), 1e-5), frame))
    film.release()
    np.savez_compressed(out / "depth.npz", disparity=np.array(maps))
    print(len(maps), "frames")
