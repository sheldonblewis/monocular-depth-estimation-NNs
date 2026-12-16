"""One camera everywhere, a second camera only where the network is unsure.

    python scripts/second_camera.py data/kitti weights/demo.pt [val|test]

For each way of choosing, the error when a share of the image tiles (or of the frames)
gets classical stereo depth and the rest keeps the network's depth.
"""
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from depth.dataset import StereoPairs
from depth.edges import outline_points
from depth.hints import hints
from depth.losses import warp
from depth.metrics import MAX_DEPTH, drive_interval, sample_map, valid_points
from depth.net import DemoNet, Dinov2Encoder
from depth.train import DEVICE, load_images

TILE, SHARES = 16, (0, 0.05, 0.1, 0.2, 0.3, 0.5, 0.75, 1)


def signals(net, left):
    """Disparity, and per-pixel guesses of the relative error, all from the left image alone."""
    net.eval()
    out = {k: [] for k in ("disparity", "left-right", "mirror", "edges")}
    with torch.no_grad():
        for x in left.split(4):
            x = x.to(DEVICE).float() / 255
            d, right = net(x)[0]
            mirrored = net(x.flip(-1))[0][0].flip(-1)
            step = F.max_pool2d(d, 5, 1, 2) + F.max_pool2d(-d, 5, 1, 2)
            for k, v in (("disparity", d), ("left-right", (warp(right, -d)[0] - d).abs() / d),
                         ("mirror", (mirrored - d).abs() / d), ("edges", step / d)):
                out[k].append(v[:, 0].cpu())
    return {k: torch.cat(v).numpy() for k, v in out.items()}


def tiles(x):
    return F.avg_pool2d(torch.as_tensor(x, dtype=torch.float32)[:, None], TILE)[:, 0].numpy()


def measure(data, weights):
    """Both depth sources, the choosing signals per tile, and every LiDAR point's tile and error with either source."""
    left, right = load_images(data)
    net = DemoNet(Dinov2Encoder(tune=4, stride=8)).to(DEVICE)
    net.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True), strict=False)
    found = signals(net, left)
    mono = found.pop("disparity")
    stereo = hints(left, right)[:, 0].float().numpy()

    # Everything is scored at LiDAR points. Each point knows its tile, and its error with and without the second camera.
    points = []
    for i, name in enumerate(data.names):
        p, lidar = data.params(name), data.lidar(name)
        H, W = p["height"], p["width"]
        ok = valid_points(lidar, H, W)
        outline = outline_points(lidar, H, W)
        for kind, (r, c, z, plane) in (("depth", (lidar["row"][ok], lidar["col"][ok], lidar["z"][ok], None)),
                                       ("outline", (*outline[:3], np.sqrt(outline[3] * outline[4])))):
            if len(z) < 50:
                continue
            r, c = r.astype(float), c.astype(float)
            y, x = np.clip((r + .5) * 192 / H, 0, 191).astype(int), np.clip((c + .5) * 640 / W, 0, 639).astype(int)
            one = sample_map(mono[i], r, c, H, W)
            two = np.where(stereo[i][y, x] > 0, stereo[i][y, x], one)
            depth = [np.minimum(p["focal"] * p["baseline"] / (np.maximum(d, 1e-6) * W), MAX_DEPTH) for d in (one, two)]
            wrong = [np.abs(d - z) / z if kind == "depth" else (d < plane) != (z < plane) for d in depth]
            points.append((i, kind, y // TILE * (640 // TILE) + x // TILE, *wrong, x, y))
    return left, mono, stereo, {k: tiles(v).reshape(len(data), -1) for k, v in found.items()}, points


if __name__ == "__main__":
    split = sys.argv[3] if len(sys.argv) > 3 else "val"
    data = StereoPairs(sys.argv[1], split, size=(640, 192))
    *_, scores, points = measure(data, sys.argv[2])
    n, cells = len(data), (192 // TILE) * (640 // TILE)
    order = lambda x: x.argsort(None).argsort().reshape(x.shape) / x.size
    scores["edges + left-right"] = order(scores["edges"]) + order(scores["left-right"])
    scores["random"] = np.random.default_rng(0).random((n, cells))
    best = np.zeros((n, cells))                       # what stereo would really gain, known only from LiDAR
    for i, kind, cell, one, two, *_ in points:
        if kind == "depth":
            best[i] += np.bincount(cell, one - two, cells)
    scores["perfect"] = best

    def curve(chosen):
        """Error per image, given which tiles of each image get stereo."""
        out = {"depth": [], "outline": []}
        for i, kind, cell, one, two, *_ in points:
            out[kind].append(np.where(chosen[i][cell], two, one).mean())
        return np.array(out["depth"]), np.array(out["outline"])

    result = {}
    for level in ("tiles", "frames"):
        print(f"\nshare of {level} with the second camera:", *(f"{s:>12.0%}" for s in SHARES))
        for name, score in scores.items():
            rank = (score.argsort(1).argsort(1) / cells if level == "tiles" else
                    np.repeat(score.mean(1).argsort().argsort()[:, None] / n, cells, 1))
            result[f"{level} {name}"] = [[e.mean() for e in curve(rank >= 1 - s)] for s in SHARES]
            print(f"{name:>38s}", *(f"{a:6.3f}/{b:.3f}" for a, b in result[f"{level} {name}"]))
    grid, place = np.linspace(0, 1, 41), lambda x: x.argsort(1).argsort(1) / cells
    result["fine"] = {"shares": grid.tolist(), **{k: [[e.mean() for e in curve(place(scores[k]) >= 1 - s)] for s in grid]
                                                  for k in ("edges", "random")}}
    print("\nedges minus random tiles, with a 95% interval over drives")
    drives = {k: np.array([data.names[p[0]][:21] for p in points if p[1] == k]) for k in ("depth", "outline")}
    for s in (0.1, 0.2, 0.3, 0.5):
        a, b = (dict(zip(drives, curve(place(scores[k]) >= 1 - s))) for k in ("edges", "random"))
        print(f"{s:>5.0%}", *(f"{k} {m:+.4f} ({lo:+.4f}, {hi:+.4f})" for k in drives for m, lo, hi in [drive_interval(a[k], b[k], drives[k])]))
    Path("runs").mkdir(exist_ok=True)
    Path(f"runs/second_camera_{split}.json").write_text(json.dumps({"shares": SHARES, **result}, default=float))
