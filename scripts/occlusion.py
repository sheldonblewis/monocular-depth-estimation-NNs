"""Draw a virtual ball into a KITTI clip, hidden by whatever the network predicts to be nearer.

    python scripts/occlusion.py WEIGHTS DRIVE --distance 16 --out runs/clip.gif [--tune 4 --stride 8 --sharpen]
"""
import argparse
import sys
from pathlib import Path

import matplotlib
import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth.dataset import StereoPairs
from depth.net import DemoNet, Dinov2Encoder
from depth.refine import sharpen
from depth.train import DEVICE, load_images, predict

CAMERA_HEIGHT, RADIUS = 1.65, 1.0       # metres


def ball(width, height, fx, fy, cx, cy, side, distance):
    """Colour, coverage and ground shadow of a shaded ball standing on the road."""
    x, y = np.meshgrid(np.arange(width), np.arange(height))
    nx = ((x - cx) / fx * distance - side) / RADIUS
    ny = ((y - cy) / fy * distance - (CAMERA_HEIGHT - RADIUS)) / RADIUS
    r2 = nx ** 2 + ny ** 2
    shade = np.clip(-0.5 * nx - 0.7 * ny + 0.5 * np.sqrt(np.clip(1 - r2, 0, 1)), 0, 1)
    colour = np.stack([0.15 + 0.3 * shade, 0.35 + 0.5 * shade, 0.6 + 0.4 * shade], -1) + 0.5 * (shade ** 20)[..., None]
    cover = np.clip((1 - np.sqrt(r2)) * RADIUS * fx / distance, 0, 1)
    shadow = 0.6 * np.clip(1 - np.hypot((x - cx - fx * side / distance) / (1.1 * fx * RADIUS / distance),
                                        (y - cy - fy * CAMERA_HEIGHT / distance) / (0.18 * fy * RADIUS / distance)), 0, 1)
    return np.clip(colour, 0, 1), cover, shadow


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("weights")
    parser.add_argument("drive", help="part of a validation drive's name, e.g. drive_0005")
    parser.add_argument("--data", default="data/kitti")
    parser.add_argument("--distance", type=float, default=16)
    parser.add_argument("--out", default="runs/clip.gif")
    parser.add_argument("--size", type=int, nargs=2, default=(640, 192))
    parser.add_argument("--tune", type=int, default=0)
    parser.add_argument("--stride", type=int, default=16)
    parser.add_argument("--sharpen", action="store_true")
    args = parser.parse_args()

    data = StereoPairs(args.data, "val", size=tuple(args.size))
    data = data.subset([i for i, name in enumerate(data.names) if args.drive in name])
    left, = load_images(data, ("left",))
    net = DemoNet(Dinov2Encoder(tune=args.tune, stride=args.stride)).to(DEVICE)
    net.load_state_dict(torch.load(args.weights, map_location=DEVICE, weights_only=True), strict=False)
    disparity = torch.tensor(predict(net, left, batch=4))[:, None]
    if args.sharpen:
        with torch.no_grad():
            disparity = torch.cat([sharpen(d.to(DEVICE), x.to(DEVICE).float() / 255).cpu()
                                   for d, x in zip(disparity.split(4), left.split(4))])

    width, height = 960, 288
    frames, colours = [], matplotlib.colormaps["magma"]
    for k, name in enumerate(data.names):
        p = data.params(name)
        sx, sy = width / p["width"], height / p["height"]
        resize = lambda a, how: np.asarray(Image.fromarray(a).resize((width, height), how))
        photo = resize(left[k].permute(1, 2, 0).numpy(), Image.LANCZOS) / 255
        d = resize(disparity[k, 0].numpy(), Image.BILINEAR)
        depth = p["focal"] * p["baseline"] / (np.maximum(d, 1e-6) * p["width"])
        colour, cover, shadow = ball(width, height, p["focal"] * sx, p["focal"] * sy, p["cx"] * sx, p["cy"] * sy,
                                     5 * np.sin(2 * np.pi * k / 45), args.distance)
        behind = np.clip((depth - args.distance) / (0.08 * args.distance) + 1, 0, 1)
        photo = photo * (1 - (shadow * behind)[..., None])
        a = (cover * behind)[..., None]
        frame = np.concatenate([photo * (1 - a) + colour * a, colours(np.clip(d / 0.1, 0, 1))[..., :3]])
        frames.append(Image.fromarray((frame * 255).round().astype(np.uint8)))
    Path(args.out).parent.mkdir(parents=True, exist_ok=True)
    frames[0].save(args.out, save_all=True, append_images=frames[1:], duration=160, loop=0)
    print(args.out, len(frames), "frames")
