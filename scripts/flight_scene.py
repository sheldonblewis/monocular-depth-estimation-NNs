"""Run the network on every frame of a flight and rebuild the buildings around the path.

    python scripts/flight_scene.py runs/flight/clip.mp4 runs/flight/path.npz weights/demo.pt runs/flight

The network gives distances from single frames. The buildings come from matching pairs of frames along the path.
"""
import sys
from pathlib import Path

import cv2
import numpy as np
import torch

sys.path[:0] = [str(Path(__file__).resolve().parents[1]), str(Path(__file__).resolve().parent)]
from depth.net import DemoNet, Dinov2Encoder
from depth.train import DEVICE
from flight_path import depth_in, read

SIZE = (640, 352)                # network input
GAP, HALF = 7, 2                 # keyframes between the two views of a pair, image shrink for matching


def pose(camera):
    return cv2.Rodrigues(camera[:3])[0], camera[3:]


def disparities(frames, weights):
    """Disparity and left-right disagreement for every frame, N x H x W each."""
    net = DemoNet(Dinov2Encoder(tune=4, stride=8)).to(DEVICE).eval()
    net.load_state_dict(torch.load(weights, map_location=DEVICE, weights_only=True), strict=False)
    from depth.losses import warp
    maps, unsure = [], []
    with torch.no_grad():
        for f in frames:
            x = torch.from_numpy(cv2.resize(f[..., ::-1], SIZE, interpolation=cv2.INTER_AREA).copy())
            d, right = net(x.permute(2, 0, 1)[None].to(DEVICE).float() / 255)[0]
            maps.append(d[0, 0].cpu().numpy())
            unsure.append(((warp(right, -d)[0] - d).abs() / d)[0, 0].cpu().numpy())
    return np.array(maps), np.array(unsure)


def pair_points(a, b, Ka, dist, ca, cb):
    """Points and grey levels matched between two frames, in path coordinates."""
    size = (a.shape[1], a.shape[0])
    (Ra, ta), (Rb, tb) = pose(ca), pose(cb)
    R = Rb @ Ra.T
    R1, R2, P1, P2, Q, _, _ = cv2.stereoRectify(Ka, dist, Ka, dist, size, R, (tb - R @ ta).reshape(3, 1), alpha=0,
                                                flags=cv2.CALIB_ZERO_DISPARITY)
    flip = P2[0, 3] > 0          # the second view is on the left
    grey = []
    for image, r, p in ((a, R1, P1), (b, R2, P2)):
        m = cv2.initUndistortRectifyMap(Ka, dist, r, p, size, cv2.CV_32FC1)
        g = cv2.remap(image, *m, cv2.INTER_LINEAR)
        grey.append(np.ascontiguousarray(g[:, ::-1]) if flip else g)
    levels = 128
    sgbm = cv2.StereoSGBM_create(0, levels, 5, 8 * 3 * 25, 32 * 3 * 25, 1, 0, 12, 120, 1, cv2.STEREO_SGBM_MODE_SGBM_3WAY)
    pad = lambda x: cv2.copyMakeBorder(x, 0, 0, levels, 0, cv2.BORDER_REPLICATE)
    d = sgbm.compute(pad(grey[0]), pad(grey[1]))[:, levels:].astype(np.float32) / 16
    texture = cv2.blur(np.abs(cv2.Sobel(cv2.cvtColor(grey[0], cv2.COLOR_BGR2GRAY), cv2.CV_32F, 1, 0)), (9, 9))
    ok = (d > 4) & (texture > 5)
    y, x = np.nonzero(ok)
    z = np.abs(P2[0, 3]) / d[ok]
    column = size[0] - 1 - x if flip else x
    X = np.column_stack([(column - P1[0, 2]) * z / P1[0, 0], (y - P1[1, 2]) * z / P1[1, 1], z])
    return (X @ R1 - ta) @ Ra, grey[0][ok]


if __name__ == "__main__":
    video, path, weights, out = sys.argv[1:]
    out, p = Path(out), np.load(path)
    frames, rate = read(video)
    h, w = frames[0].shape[:2]
    cameras, f, X, obs = p["cameras"], float(p["focal"]) * w, p["points"], p["observations"]
    maps, unsure = disparities(frames, weights)

    # One scale for the whole flight: the median ratio between the network's depth and the path's depth.
    ci, pi = obs[:, 0].astype(int), obs[:, 1].astype(int)
    z = depth_in(cameras[ci], X[pi])
    u, v = ((obs[:, 2] + w / 2) / w * SIZE[0]).astype(int), ((obs[:, 3] + h / 2) / h * SIZE[1]).astype(int)
    d = maps[ci * int(p["step"]), v.clip(0, SIZE[1] - 1), u.clip(0, SIZE[0] - 1)]
    predicted = float(p["focal"]) * 0.532 / d          # the baseline of the training cameras, in metres
    ratio = predicted / z
    scale = np.median(ratio)
    error = np.abs(predicted / scale - z) / z
    rank = lambda x: x.argsort().argsort()
    print(f"metres per path unit {scale:.2f}, middle half of ratios {np.percentile(ratio, 25):.2f} to {np.percentile(ratio, 75):.2f}")
    print(f"network against path at {len(z)} points: relative error mean {error.mean():.3f}, median {np.median(error):.3f}; "
          f"rank correlation {np.corrcoef(rank(predicted), rank(z))[0, 1]:.3f}")
    for lo, hi in zip((0, 20, 40, 60, 80), (20, 40, 60, 80, 100)):
        a, b = np.percentile(z, (lo, hi))
        g = (z >= a) & (z <= b)
        print(f"   path depth {a * scale:5.1f} to {b * scale:5.1f} m: ratio to network {np.median(ratio[g]) / scale:.2f}")

    small = [cv2.resize(frames[k * int(p["step"])], (w // HALF, h // HALF), interpolation=cv2.INTER_AREA) for k in range(len(cameras))]
    K = np.array([[f / HALF, 0, w / HALF / 2], [0, f / HALF, h / HALF / 2], [0, 0, 1]])
    lens = np.array([float(p["distortion"]), 0, 0, 0, 0])
    cloud, colour, source = [], [], []
    for k in range(0, len(cameras) - GAP, 2):
        a, c = pair_points(small[k], small[k + GAP], K, lens, cameras[k], cameras[k + GAP])
        cloud.append(a), colour.append(c), source.append(np.full(len(a), k))
    cloud, colour, source = map(np.concatenate, (cloud, colour, source))
    near = np.linalg.norm(cloud, axis=1) < 60
    cloud, colour, source = cloud[near], colour[near], source[near]
    # Keep cells of 0.1 units that at least three pairs agree on.
    cell = np.floor(cloud / 0.1).astype(np.int64)
    _, where = np.unique(cell, axis=0, return_inverse=True)
    where = where.ravel()
    votes = np.bincount(np.unique(np.column_stack([where, source]), axis=0)[:, 0])
    count = np.bincount(where)
    mean = lambda x: np.column_stack([np.bincount(where, x[:, i]) / count for i in range(3)])
    keep = votes >= 3
    cloud, colour = mean(cloud)[keep], mean(colour.astype(float))[keep][:, ::-1]
    print(f"{len(cloud)} scene points from {keep.size} cells")
    np.savez_compressed(out / "scene.npz", cloud=cloud.astype(np.float32), colour=colour.astype(np.uint8), scale=scale,
                        maps=maps.astype(np.float16), unsure=unsure.astype(np.float16))
