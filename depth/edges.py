"""Occlusion error: near real object outlines, how often is a virtual object drawn on the wrong side?"""
import numpy as np
import torch
import torch.nn.functional as F

from depth.metrics import sample_map, valid_points


def box_max(x, rows, cols):
    """Maximum over a (2 rows + 1) x (2 cols + 1) window, one axis at a time."""
    x = F.max_pool2d(x, (2 * rows + 1, 1), 1, (rows, 0))
    return F.max_pool2d(x, (1, 2 * cols + 1), 1, (0, cols))


def visible(lidar, height, width):
    """Drop background points that the LiDAR, above the camera, sees past a nearer object."""
    r, c, z = lidar["row"].astype(int), lidar["col"].astype(int), lidar["z"]
    image = np.full((height, width), -1e9, np.float32)
    image[r, c] = -z
    near = -box_max(torch.tensor(image)[None, None], 4, 4)[0, 0].numpy()[r, c]
    keep = z < near * 1.15 + 0.3
    return {k: v[keep] for k, v in lidar.items()}


def outline_points(lidar, height, width, reach=18, ratio=1.4):
    """Points with a much nearer or farther point within `reach` columns: row, col, depth, near side, far side."""
    lidar = visible(lidar, height, width)
    ok = valid_points(lidar, height, width)
    r, c, z = lidar["row"][ok].astype(int), lidar["col"][ok].astype(int), lidar["z"][ok]
    near, far = np.full((height, width), -1e9, np.float32), np.full((height, width), -1e9, np.float32)
    near[r, c], far[r, c] = -z, z
    pool = lambda x: box_max(torch.tensor(x)[None, None], 2, reach)[0, 0].numpy()[r, c]
    lo, hi = -pool(near), pool(far)
    e = hi / lo > ratio
    return r[e], c[e], z[e], lo[e], hi[e]


CACHE = {}                # reference points never change, and finding them is slow


def occlusion_error(data, maps):
    """Per image. The virtual object sits halfway, in log depth, between the near and far side."""
    out = []
    for name, d in zip(data.names, maps):
        p = data.params(name)
        if name not in CACHE:
            CACHE[name] = outline_points(data.lidar(name), p["height"], p["width"])
        r, c, z, lo, hi = CACHE[name]
        if len(z) < 50:
            out.append(np.nan)
            continue
        q = np.maximum(sample_map(d, r, c, p["height"], p["width"]), 1e-6)
        mine, plane = p["focal"] * p["baseline"] / (q * p["width"]), np.sqrt(lo * hi)
        out.append(((mine < plane) != (z < plane)).mean())
    return np.array(out)
