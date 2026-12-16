"""Sharpen a disparity map with the photo as a guide."""
import torch
import torch.nn.functional as F


def sharpen(disparity, image, strength=300.0, sigma=0.03, steps=150):
    """Minimise sum (u - d)^2 + w_pq (u_p - u_q)^2 by conjugate gradients, with w_pq small across image edges.

    disparity: B x 1 x H x W. image: B x 3 x H x W in [0, 1].
    """
    weight = lambda step: strength * torch.exp(-(step ** 2).sum(1, keepdim=True) / (2 * sigma ** 2))
    wx = weight(image[..., 1:] - image[..., :-1])
    wy = weight(image[..., 1:, :] - image[..., :-1, :])

    def apply(u):
        gx, gy = wx * (u[..., 1:] - u[..., :-1]), wy * (u[..., 1:, :] - u[..., :-1, :])
        return u + F.pad(gx, (1, 0)) - F.pad(gx, (0, 1)) + F.pad(gy, (0, 0, 1, 0)) - F.pad(gy, (0, 0, 0, 1))

    dot = lambda a, b: (a * b).sum((1, 2, 3), keepdim=True)
    u = disparity.clone()
    residual = disparity - apply(u)
    direction, size = residual, dot(residual, residual)
    for _ in range(steps):
        image_of = apply(direction)
        length = size / dot(direction, image_of).clamp(min=1e-12)
        u, residual = u + length * direction, residual - length * image_of
        new = dot(residual, residual)
        direction, size = residual + new / size.clamp(min=1e-12) * direction, new
    return u
