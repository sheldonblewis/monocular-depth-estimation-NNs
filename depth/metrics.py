"""Standard KITTI depth metrics, with predictions in metres and no rescaling to the ground truth."""
import numpy as np

MIN_DEPTH, MAX_DEPTH = 1e-3, 80.0
NAMES = ("abs_rel", "sq_rel", "rmse", "rmse_log", "d<1.25", "d<1.25^2", "d<1.25^3")


def valid_points(lidar, height, width):
    """Points under 80 m inside the crop of Garg et al. 2016, as is usual for the Eigen split."""
    row, col, z = lidar["row"], lidar["col"], lidar["z"]
    return ((z > MIN_DEPTH) & (z < MAX_DEPTH)
            & (row >= int(0.40810811 * height)) & (row < int(0.99189189 * height))
            & (col >= int(0.03594771 * width)) & (col < int(0.96405229 * width)))


def sample_map(values, row, col, height, width):
    """Bilinear lookup of a small H x W map at pixels of the original height x width image."""
    h, w = values.shape
    y = np.clip((row + 0.5) * h / height - 0.5, 0, h - 1)
    x = np.clip((col + 0.5) * w / width - 0.5, 0, w - 1)
    y0, x0 = np.minimum(y.astype(int), h - 2), np.minimum(x.astype(int), w - 2)
    ty, tx = y - y0, x - x0
    return ((1 - ty) * ((1 - tx) * values[y0, x0] + tx * values[y0, x0 + 1])
            + ty * ((1 - tx) * values[y0 + 1, x0] + tx * values[y0 + 1, x0 + 1]))


def depth_metrics(predicted, truth):
    p = np.clip(predicted, MIN_DEPTH, MAX_DEPTH)
    ratio = np.maximum(p / truth, truth / p)
    return np.array([np.mean(np.abs(p - truth) / truth), np.mean((p - truth) ** 2 / truth),
                     np.sqrt(np.mean((p - truth) ** 2)),
                     np.sqrt(np.mean((np.log(p) - np.log(truth)) ** 2)),
                     *(np.mean(ratio < 1.25 ** k) for k in (1, 2, 3))])


def evaluate_disparity(disparity, lidar, params):
    """Metrics for one image from an H x W disparity map (fraction of width)."""
    height, width = params["height"], params["width"]
    ok = valid_points(lidar, height, width)
    row, col, truth = lidar["row"][ok], lidar["col"][ok], lidar["z"][ok]
    d = np.maximum(sample_map(disparity, row, col, height, width), 1e-6)
    return depth_metrics(params["focal"] * params["baseline"] / (d * width), truth)


def score(data, disparities):
    """Metrics per image, N x 7, for a list of disparity maps."""
    return np.array([evaluate_disparity(d, data.lidar(name), data.params(name))
                     for name, d in zip(data.names, disparities)])


def drive_interval(a, b, drives, draws=10000, seed=0):
    """Mean of a - b over images, with a 95% interval from resampling whole drives.

    Frames of one drive look alike, so drives, not frames, are the independent samples.
    """
    _, index = np.unique(drives, return_inverse=True)
    total, count = np.bincount(index, a - b), np.bincount(index)
    pick = np.random.default_rng(seed).integers(0, len(count), (draws, len(count)))
    means = total[pick].sum(1) / count[pick].sum(1)
    return (a - b).mean(), *np.percentile(means, [2.5, 97.5])
