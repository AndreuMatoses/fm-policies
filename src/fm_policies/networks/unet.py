"""U-Net vector field for images.

Based on the lab code of Holderrieth & Erives, https://github.com/eje24/iap-diffusion-labs (MIT).
"""

from itertools import pairwise

import torch
import torch.nn as nn

from fm_policies.networks.dit import FourierEncoder
from fm_policies.networks.mlp import MLP


class ResidualLayer(nn.Module):
    """Two convolution blocks. The conditioning vector is added between them."""

    def __init__(self, channels: int, cond_dim: int):
        super().__init__()
        self.block1 = nn.Sequential(nn.SiLU(), nn.BatchNorm2d(channels), nn.Conv2d(channels, channels, 3, padding=1))
        self.block2 = nn.Sequential(nn.SiLU(), nn.BatchNorm2d(channels), nn.Conv2d(channels, channels, 3, padding=1))
        self.cond_adapter = MLP([cond_dim, cond_dim, channels])

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        """x: b c h w, c: b d -> b c h w"""
        h = self.block1(x) + self.cond_adapter(c)[:, :, None, None]
        return x + self.block2(h)


class UNetVectorField(nn.Module):
    """U-Net vector field. Each level halves the resolution; `channels` lists the width of each level.

    Class labels as in `fm_policies.models`: `num_classes=K` keeps one more embedding for the
    null label K, and `y=None` means the null label.
    """

    def __init__(self, channels: list[int], num_residual_layers: int = 2, data_channels: int = 1,
                 cond_dim: int = 64, num_classes: int | None = None):  # fmt: skip
        super().__init__()
        self.null_label = num_classes
        self.time_embedder = FourierEncoder(cond_dim)
        self.y_embedder = nn.Embedding(num_classes + 1, cond_dim) if num_classes is not None else None

        def layers(width):
            return nn.ModuleList([ResidualLayer(width, cond_dim) for _ in range(num_residual_layers)])

        self.init_conv = nn.Sequential(
            nn.Conv2d(data_channels, channels[0], 3, padding=1), nn.BatchNorm2d(channels[0]), nn.SiLU()
        )
        pairs = list(pairwise(channels))
        self.down_layers = nn.ModuleList([layers(c) for c, _ in pairs])
        self.downsample = nn.ModuleList([nn.Conv2d(c, c_next, 3, stride=2, padding=1) for c, c_next in pairs])
        self.mid_layers = layers(channels[-1])
        self.upsample = nn.ModuleList([
            nn.Sequential(nn.Upsample(scale_factor=2, mode="bilinear"), nn.Conv2d(c_next, c, 3, padding=1))
            for c, c_next in reversed(pairs)
        ])  # fmt: skip
        self.up_layers = nn.ModuleList([layers(c) for c, _ in reversed(pairs)])
        self.final_conv = nn.Conv2d(channels[0], data_channels, 3, padding=1)

    def forward(self, xt: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """xt: b c h w, t: b, y: b (long) -> u: b c h w"""
        c = self.time_embedder(t)
        if self.y_embedder is not None:
            if y is None:
                y = torch.full_like(t, self.null_label, dtype=torch.long)
            c = c + self.y_embedder(y)

        x = self.init_conv(xt)
        skips = []
        for level, down in zip(self.down_layers, self.downsample):
            for layer in level:
                x = layer(x, c)
            x = down(x)
            skips.append(x)
        for layer in self.mid_layers:
            x = layer(x, c)
        for up, level in zip(self.upsample, self.up_layers):
            x = up(x + skips.pop())
            for layer in level:
                x = layer(x, c)
        return self.final_conv(x)
