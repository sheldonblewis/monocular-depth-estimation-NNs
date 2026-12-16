"""Two references for the network: a guess that ignores the image, and stereo without a network."""
import numpy as np
import torch
import torch.nn.functional as F

from .losses import stereo_loss
from .metrics import valid_points

MAX_DISPARITY = 0.3


def average_depth_baseline(data, rows=48):
    """Mean log-depth per image row, from LiDAR of the *other* drives. Ignores the image."""
    sums = []
    for name in data.names:
        p, points = data.params(name), data.lidar(name)
        ok = valid_points(points, p["height"], p["width"])
        bins = (points["row"][ok].astype(float) * rows / p["height"]).astype(int)
        sums.append((np.bincount(bins, np.log(points["z"][ok]), rows), np.bincount(bins, minlength=rows)))
    sums, drives = np.array(sums), np.array([name[:21] for name in data.names])
    out = []
    for name in data.names:
        total, count = sums[drives != name[:21]].sum(0)
        seen = np.flatnonzero(count)
        depth = np.exp(np.interp(np.arange(rows), seen, total[seen] / count[seen]))
        p = data.params(name)
        out.append(np.repeat((p["focal"] * p["baseline"] / (depth * p["width"]))[:, None], 64, 1))
    return out


def optimise(left, right, steps=250, scales=(16, 8, 4, 2, 1), start=0.03, **options):
    """Coarse-to-fine gradient descent on the disparity of every pixel.

    Uses both images and no network. Starts from a flat plane.
    """
    n, _, h, w = left.shape
    logit = torch.logit(torch.tensor(start / MAX_DISPARITY))
    free = torch.full((n, 2, h // scales[0], w // scales[0]), logit.item(), device=left.device)
    for s in scales:
        size = (h // s, w // s)
        l, r = (F.interpolate(x, size, mode="area") for x in (left, right))
        free = F.interpolate(free, size, mode="bilinear", align_corners=False).detach().requires_grad_()
        adam = torch.optim.Adam([free], lr=0.05)
        for _ in range(steps):
            d = MAX_DISPARITY * torch.sigmoid(free)
            loss, _ = stereo_loss(d[:, :1], d[:, 1:], l, r, **options)
            adam.zero_grad()
            (loss * n).backward()
            adam.step()
    return d.detach()
