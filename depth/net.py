"""Depth network with a DINOv2 encoder, optionally fine-tuned and optionally on a finer patch grid."""
import torch
import torch.nn as nn
import torch.nn.functional as F

from depth.model import MAX_DISPARITY, DepthNet


class Block(nn.Module):
    """Transformer block with layer scale. Parameter names match the official DINOv2 checkpoint."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, 3 * dim), "proj": nn.Linear(dim, dim)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, 4 * dim), "fc2": nn.Linear(4 * dim, dim)})
        self.ls1, self.ls2 = (nn.ParameterDict({"gamma": nn.Parameter(torch.ones(dim))}) for _ in range(2))

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.ls1["gamma"] * self.attn["proj"](y)
        return x + self.ls2["gamma"] * self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class Dinov2Encoder(nn.Module):
    """DINOv2 ViT-S/14 (Oquab et al. 2023). The image is resized so that patches fall on a 1/`stride` grid.

    The last `tune` blocks are trainable; everything before them is frozen.
    """

    def __init__(self, weights="weights/dinov2_vits14_pretrain.pth", layers=(3, 6, 9, 12), tune=0,
                 stride=16, dim=384, heads=6):
        super().__init__()
        self.layers, self.dims, self.tune, self.stride = layers, [dim] * len(layers), tune, stride
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, 14, 14)})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 37 * 37, dim))
        self.mask_token = nn.Parameter(torch.zeros(1, dim))      # unused, but part of the checkpoint
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(12))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)
        self.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.requires_grad_(False)
        if tune:
            self.blocks[-tune:].requires_grad_(True)
            self.norm.requires_grad_(True)

    def positions(self, h, w):
        grid = self.pos_embed[:, 1:].transpose(1, 2).view(1, -1, 37, 37)
        grid = F.interpolate(grid, (h, w), mode="bicubic", align_corners=False)
        return torch.cat([self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    def forward(self, image):
        h, w = image.shape[-2] // self.stride, image.shape[-1] // self.stride
        x = F.interpolate((image - self.mean) / self.std, (14 * h, 14 * w), mode="bilinear", align_corners=False)
        with torch.no_grad():
            x = self.patch_embed["proj"](x)
            x = torch.cat([self.cls_token.expand(len(x), -1, -1), x.flatten(2).transpose(1, 2)], 1)
            x = x + self.positions(h, w)
        maps = []
        for depth, block in enumerate(self.blocks, 1):
            with torch.set_grad_enabled(torch.is_grad_enabled() and depth > 12 - self.tune):
                x = block(x)
            if depth in self.layers:
                maps.append(self.norm(x)[:, 1:].transpose(1, 2).reshape(len(x), -1, h, w))
        return maps


class DemoNet(DepthNet):
    """Coarse-to-fine decoder. With a stride-8 encoder, its features also enter directly at 1/8 resolution."""

    def __init__(self, encoder):
        super().__init__(encoder)
        self.dense = encoder.stride == 8
        if self.dense:
            self.add = nn.Conv2d(64 * len(encoder.dims), self.up[0][0].out_channels, 1)

    def forward(self, left):
        x = torch.cat([r(m) for r, m in zip(self.reduce, self.encoder(left))], 1)
        fine = x
        x = self.fuse(F.avg_pool2d(x, 2) if self.dense else x)
        detail, y = [], left - 0.5
        for layer in self.detail:
            y = layer(y)
            detail.append(y)
        outputs, logit = [], 0
        for i, (up, merge, head, skip) in enumerate(zip(self.up, self.merge, self.heads, detail[::-1] + [None])):
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
            if i == 0 and self.dense:
                x = x + self.add(fine)
            x = merge(x if skip is None else torch.cat([x, skip], 1))
            if outputs:
                logit = F.interpolate(logit, scale_factor=2, mode="bilinear", align_corners=False)
            logit = logit + head(x)
            d = MAX_DISPARITY * torch.sigmoid(logit.float())
            outputs.append((d[:, :1], d[:, 1:]))
        return outputs[::-1]
