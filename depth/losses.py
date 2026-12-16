"""Self-supervised stereo loss, written as a classical stereo energy:

    E(d) = sum_p D_p(d_p)  +  sum_{pq in N} w_pq |d_p - d_q|

with w_pq = lambda * exp(-||I_p - I_q||^2 / (2 sigma^2)) on the 4-connected grid.
The left-right consistency term and the SSIM form of photo-consistency follow Godard et al. 2017.

Disparities are B x 1 x H x W, positive, as fractions of image width. A left pixel x matches
the right pixel x - d_left(x); a right pixel x matches the left pixel x + d_right(x).
"""
import torch
import torch.nn.functional as F


def warp(source, shift):
    """Sample `source` at x + shift (fraction of width), linearly between columns.

    Returns the result and a mask of pixels whose sample falls inside the image.
    """
    width = source.shape[-1]
    x = torch.arange(width, device=source.device, dtype=source.dtype) + shift * width
    inside = (x >= 0) & (x <= width - 1)
    x = x.clamp(0, width - 1)
    x0 = x.detach().floor().clamp(max=width - 2)
    t = x - x0
    i0 = x0.long().expand(-1, source.shape[1], -1, -1)
    return (1 - t) * source.gather(3, i0) + t * source.gather(3, i0 + 1), inside


def ssim_distance(a, b):
    """(1 - SSIM) / 2 over 3 x 3 windows, averaged over colour."""
    pool = lambda z: F.avg_pool2d(F.pad(z, (1, 1, 1, 1), mode="replicate"), 3, 1)
    mean_a, mean_b = pool(a), pool(b)
    var_a, var_b = pool(a * a) - mean_a ** 2, pool(b * b) - mean_b ** 2
    cov = pool(a * b) - mean_a * mean_b
    c1, c2 = 0.01 ** 2, 0.03 ** 2
    ssim = ((2 * mean_a * mean_b + c1) * (2 * cov + c2)
            / ((mean_a ** 2 + mean_b ** 2 + c1) * (var_a + var_b + c2)))
    return ((1 - ssim) / 2).clamp(0, 1).mean(1, keepdim=True)


def photo_difference(a, b, kind):
    """Per-pixel photo-consistency cost D_p."""
    if kind == "ssd":
        return ((a - b) ** 2).mean(1, keepdim=True)
    absolute = (a - b).abs().mean(1, keepdim=True)
    if kind == "abs":
        return absolute
    if kind == "robust":                    # saturates at occlusions
        return 1 - torch.exp(-((a - b) ** 2).mean(1, keepdim=True) / 0.1 ** 2)
    if kind == "ssim":                      # Godard et al. 2017
        return 0.85 * ssim_distance(a, b) + 0.15 * absolute
    raise ValueError(kind)


def regularity(disparity, image, sigma):
    """Mean of w_pq |d_p - d_q| over horizontal and vertical neighbours (lambda = 1), d in pixels."""
    d = disparity * disparity.shape[-1]
    total = 0
    for axis in (2, 3):
        n = d.shape[axis]
        step = lambda z: z.narrow(axis, 1, n - 1) - z.narrow(axis, 0, n - 1)
        weight = torch.exp(-(step(image) ** 2).sum(1, keepdim=True) / (2 * sigma ** 2))
        total = total + (weight * step(d).abs()).mean()
    return total


def masked_mean(value, mask):
    return (value * mask).sum() / mask.sum().clamp(min=1)


def stereo_loss(d_left, d_right, left, right, photo="ssim", lam=0.01, sigma=0.1, lr=0.01):
    """Total loss and its parts. `lam` and `lr` weight regularity and left-right consistency."""
    width = left.shape[-1]
    made_left, in_left = warp(right, -d_left)
    made_right, in_right = warp(left, d_right)
    parts = {"photo": masked_mean(photo_difference(made_left, left, photo), in_left)
                      + masked_mean(photo_difference(made_right, right, photo), in_right)}
    if lam:
        parts["regularity"] = lam * (regularity(d_left, left, sigma) + regularity(d_right, right, sigma))
    if lr:
        seen_left, _ = warp(d_right, -d_left)
        seen_right, _ = warp(d_left, d_right)
        parts["left-right"] = lr * width * (masked_mean((seen_left - d_left).abs(), in_left)
                                            + masked_mean((seen_right - d_right).abs(), in_right))
    return sum(parts.values()), parts


def multiscale_loss(outputs, left, right, **options):
    """`stereo_loss` averaged over the network's output scales (Godard et al. 2017)."""
    total, parts = 0, {}
    for d_left, d_right in outputs:
        size = d_left.shape[-2:]
        l, r = (F.interpolate(x, size, mode="area") for x in (left, right))
        loss, terms = stereo_loss(d_left, d_right, l, r, **options)
        total = total + loss / len(outputs)
        for name, value in terms.items():
            parts[name] = parts.get(name, 0) + value.detach() / len(outputs)
    return total, parts
