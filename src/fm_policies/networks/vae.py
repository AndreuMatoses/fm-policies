"""Convolutional VAE with attention, for latent flow matching.

Based on the lab code of Holderrieth & Erives, https://github.com/eje24/iap-diffusion-labs (MIT).
"""

from itertools import pairwise

import torch
import torch.nn as nn
from einops import rearrange

from fm_policies.networks.mlp import MLP


class ResidualBlock(nn.Module):
    def __init__(self, channels: int):
        super().__init__()
        self.net = nn.Sequential(
            nn.GroupNorm(1, channels),
            nn.Conv2d(channels, channels, kernel_size=3, padding=1),
            nn.SiLU(),
            nn.Conv2d(channels, channels, kernel_size=1),
        )
        nn.init.zeros_(self.net[-1].weight)
        nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: b c h w -> b c h w"""
        return x + self.net(x)


class AttnBlock(nn.Module):
    """Self-attention over the pixels, then a feedforward."""

    def __init__(self, channels: int):
        super().__init__()
        self.norm1 = nn.LayerNorm(channels)
        self.attn = nn.MultiheadAttention(channels, 1, batch_first=True)
        self.norm2 = nn.LayerNorm(channels)
        self.ff = MLP([channels, 2 * channels, channels], zero_init=True)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: b c h w -> b c h w"""
        height = x.shape[2]
        x = rearrange(x, "b c h w -> b (h w) c")
        h = self.norm1(x)
        x = x + self.attn(h, h, h, need_weights=False)[0]
        x = x + self.ff(self.norm2(x))
        return rearrange(x, "b (h w) c -> b c h w", h=height)


class Stage(nn.Module):
    """Two residual blocks and attention, then an optional change of resolution."""

    def __init__(self, channels: int, resample: nn.Module | None = None):
        super().__init__()
        self.net = nn.Sequential(ResidualBlock(channels), ResidualBlock(channels), AttnBlock(channels))
        self.resample = resample or nn.Identity()

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.resample(self.net(x))


class VAE(nn.Module):
    """Each stage but the last halves the resolution; the latent has `hidden_channels[-1]` channels.

    The encoder and the decoder predict a mean and one learned scalar log-variance.
    """

    def __init__(self, data_channels: int, hidden_channels: list[int], beta: float = 0.1):
        super().__init__()
        self.beta = beta  # weight of the KL term
        pairs = list(pairwise(hidden_channels))

        down = [Stage(c, nn.Conv2d(c, c_next, kernel_size=3, stride=2, padding=1)) for c, c_next in pairs]
        z_dim = hidden_channels[-1]
        self.encoder = nn.Sequential(
            nn.Conv2d(data_channels, hidden_channels[0], kernel_size=3, padding=1),
            *down,
            Stage(z_dim),
            nn.GroupNorm(1, z_dim),
            nn.Conv2d(z_dim, z_dim, kernel_size=1),
        )
        up = [
            Stage(c_next, nn.Sequential(nn.Upsample(scale_factor=2), nn.Conv2d(c_next, c, kernel_size=3, padding=1)))
            for c, c_next in reversed(pairs)
        ]
        self.decoder = nn.Sequential(
            *up,
            Stage(hidden_channels[0]),
            nn.GroupNorm(1, hidden_channels[0]),
            nn.Conv2d(hidden_channels[0], data_channels, kernel_size=1),
        )
        self.z_logvar = nn.Parameter(torch.zeros(()))
        self.x_logvar = nn.Parameter(torch.zeros(()))

    def encode(self, x: torch.Tensor, sample: bool = True) -> torch.Tensor:
        """x: b c h w -> z: b c_z h_z w_z. `sample` adds the posterior noise to the mean."""
        z_mean = self.encoder(x)
        return z_mean + torch.exp(0.5 * self.z_logvar) * torch.randn_like(z_mean) if sample else z_mean

    def decode(self, z: torch.Tensor) -> torch.Tensor:
        """z: b c_z h_z w_z -> mean of x: b c h w"""
        return self.decoder(z)

    def loss(self, x: torch.Tensor) -> torch.Tensor:
        """Negative ELBO with a Gaussian likelihood: beta * KL + reconstruction."""
        z_mean = self.encoder(x)
        x_mean = self.decoder(z_mean + torch.exp(0.5 * self.z_logvar) * torch.randn_like(z_mean))
        kl = (z_mean.pow(2) + torch.exp(self.z_logvar) - self.z_logvar - 1).mean()
        reconstruction = ((x - x_mean).pow(2) / (torch.exp(self.x_logvar) + 1e-6) + self.x_logvar).mean()
        return self.beta * kl + reconstruction
