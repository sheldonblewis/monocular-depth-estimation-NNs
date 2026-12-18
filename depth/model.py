"""Depth network: an encoder and a small trainable decoder.

The network sees only the left image and predicts disparity for both views. Any encoder that
has a `dims` list and returns that many feature maps at 1/16 resolution can be swapped in.
"""
import torch
import torch.nn as nn
import torch.nn.functional as F

MAX_DISPARITY = 0.3      # fraction of image width, as in Godard et al. 2017


def conv(inputs, outputs, stride=1):
    return nn.Sequential(nn.Conv2d(inputs, outputs, 3, stride, 1), nn.GroupNorm(8, outputs), nn.ELU())


class Block(nn.Module):
    """Transformer block. Parameter names match the official DINO checkpoint."""

    def __init__(self, dim, heads):
        super().__init__()
        self.heads = heads
        self.norm1, self.norm2 = nn.LayerNorm(dim, eps=1e-6), nn.LayerNorm(dim, eps=1e-6)
        self.attn = nn.ModuleDict({"qkv": nn.Linear(dim, 3 * dim), "proj": nn.Linear(dim, dim)})
        self.mlp = nn.ModuleDict({"fc1": nn.Linear(dim, 4 * dim), "fc2": nn.Linear(4 * dim, dim)})

    def forward(self, x):
        b, n, c = x.shape
        q, k, v = self.attn["qkv"](self.norm1(x)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        y = F.scaled_dot_product_attention(q, k, v).transpose(1, 2).reshape(b, n, c)
        x = x + self.attn["proj"](y)
        return x + self.mlp["fc2"](F.gelu(self.mlp["fc1"](self.norm2(x))))


class DinoEncoder(nn.Module):
    """DINO ViT-S/16 (Caron et al. 2021), frozen. Returns patch features from four depths.

    Weights: https://dl.fbaipublicfiles.com/dino/dino_deitsmall16_pretrain/dino_deitsmall16_pretrain.pth
    """

    def __init__(self, weights="weights/dino_deitsmall16_pretrain.pth",
                 layers=(3, 6, 9, 12), dim=384, heads=6):
        super().__init__()
        self.layers, self.dims = layers, [dim] * len(layers)
        self.patch_embed = nn.ModuleDict({"proj": nn.Conv2d(3, dim, 16, 16)})
        self.cls_token = nn.Parameter(torch.zeros(1, 1, dim))
        self.pos_embed = nn.Parameter(torch.zeros(1, 1 + 14 * 14, dim))
        self.blocks = nn.ModuleList(Block(dim, heads) for _ in range(12))
        self.norm = nn.LayerNorm(dim, eps=1e-6)
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406]).view(3, 1, 1), persistent=False)
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225]).view(3, 1, 1), persistent=False)
        self.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
        self.requires_grad_(False)

    def positions(self, h, w):
        """The 14 x 14 position embedding, resized to the patch grid."""
        grid = self.pos_embed[:, 1:].transpose(1, 2).view(1, -1, 14, 14)
        grid = F.interpolate(grid, (h, w), mode="bicubic", align_corners=False)
        return torch.cat([self.pos_embed[:, :1], grid.flatten(2).transpose(1, 2)], 1)

    @torch.no_grad()
    def forward(self, image):
        x = self.patch_embed["proj"]((image - self.mean) / self.std)
        h, w = x.shape[-2:]
        x = torch.cat([self.cls_token.expand(len(x), -1, -1), x.flatten(2).transpose(1, 2)], 1)
        x = x + self.positions(h, w)
        maps = []
        for depth, block in enumerate(self.blocks, 1):
            x = block(x)
            if depth in self.layers:
                maps.append(self.norm(x)[:, 1:].transpose(1, 2).reshape(len(x), -1, h, w))
        return maps


class DepthNet(nn.Module):
    """Encoder features are fused at 1/16 resolution, then upsampled in four steps.

    A few small convolutions on the image supply the fine detail lost at 1/16 resolution.
    Each scale refines the disparity of the coarser one. Predicting every scale separately
    fails: at full resolution, matching only guides disparities that are already nearly right,
    so that output settles on a flat plane.
    Returns (left, right) disparity pairs from full to 1/8 resolution.
    """

    def __init__(self, encoder, widths=(128, 64, 32, 16)):
        super().__init__()
        self.encoder = encoder
        self.reduce = nn.ModuleList(nn.Conv2d(d, 64, 1) for d in encoder.dims)
        self.fuse = conv(64 * len(encoder.dims), 256)
        self.detail = nn.ModuleList([conv(3, 16, 2), conv(16, 32, 2), conv(32, 64, 2)])
        skips = (64, 32, 16, 0)
        before = (256,) + tuple(widths[:-1])
        self.up = nn.ModuleList(conv(b, w) for b, w in zip(before, widths))
        self.merge = nn.ModuleList(conv(w + s, w) for w, s in zip(widths, skips))
        self.heads = nn.ModuleList(nn.Conv2d(w, 2, 3, 1, 1) for w in widths)
        for i, head in enumerate(self.heads):
            nn.init.normal_(head.weight, std=0.01)
            # Start near 3% of the width, a typical road-scene disparity, with no refinement.
            nn.init.constant_(head.bias, -2.2 if i == 0 else 0)

    def forward(self, left):
        x = self.fuse(torch.cat([r(m) for r, m in zip(self.reduce, self.encoder(left))], 1))
        detail, y = [], left - 0.5
        for layer in self.detail:
            y = layer(y)
            detail.append(y)
        outputs, logit = [], 0
        for up, merge, head, skip in zip(self.up, self.merge, self.heads, detail[::-1] + [None]):
            x = up(F.interpolate(x, scale_factor=2, mode="nearest"))
            x = merge(x if skip is None else torch.cat([x, skip], 1))
            if outputs:
                logit = F.interpolate(logit, scale_factor=2, mode="bilinear", align_corners=False)
            logit = logit + head(x)
            d = MAX_DISPARITY * torch.sigmoid(logit)
            outputs.append((d[:, :1], d[:, 1:]))
        return outputs[::-1]

    def trainable(self):
        return [p for p in self.parameters() if p.requires_grad]
