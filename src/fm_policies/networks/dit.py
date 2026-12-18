"""Diffusion Transformer (DiT) blocks.

Based on the lab code of Holderrieth & Erives, https://github.com/eje24/iap-diffusion-labs (MIT).
DiT: Peebles & Xie, "Scalable Diffusion Models with Transformers" (2023), https://arxiv.org/abs/2212.09748
"""

import math

import torch
import torch.nn as nn
from einops.layers.torch import Rearrange

from fm_policies.networks.mlp import GLU, MLP


def _pair(v: int | tuple[int, int]) -> tuple[int, int]:
    return tuple(v) if isinstance(v, (tuple, list)) else (v, v)


class FourierEncoder(nn.Module):
    """Learned Fourier features of the flow time.

    Based on https://github.com/lucidrains/denoising-diffusion-pytorch (karras_unet.py).
    """

    def __init__(self, dim: int):
        super().__init__()
        assert dim % 2 == 0
        self.weights = nn.Parameter(torch.randn(1, dim // 2))

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        """t: b -> b d"""
        freqs = t.view(-1, 1) * self.weights * 2 * math.pi  # b d/2
        return torch.cat([torch.sin(freqs), torch.cos(freqs)], dim=-1) * math.sqrt(2)


class Patchifier(nn.Module):
    """Image -> patch tokens."""

    def __init__(self, img_size: int | tuple[int, int], patch_size: int | tuple[int, int], c_in: int, dim: int):
        super().__init__()
        (img_h, img_w), (patch_h, patch_w) = _pair(img_size), _pair(patch_size)
        assert img_h % patch_h == 0 and img_w % patch_w == 0, "image size must be divisible by patch size"
        self.n_tokens = (img_h // patch_h) * (img_w // patch_w)
        self.net = nn.Sequential(
            nn.Conv2d(c_in, dim, kernel_size=(patch_h, patch_w), stride=(patch_h, patch_w)),
            Rearrange("b d h w -> b (h w) d"),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: b c h w -> b n d"""
        return self.net(x)


class Depatchifier(nn.Module):
    """Patch tokens -> image."""

    def __init__(
        self,
        img_size: int | tuple[int, int],
        patch_size: int | tuple[int, int],
        dim: int,
        final_dim: int,
        c_out: int,
    ):
        super().__init__()
        (img_h, img_w), (patch_h, patch_w) = _pair(img_size), _pair(patch_size)
        h, w = img_h // patch_h, img_w // patch_w  # patches along each axis
        self.net = nn.Sequential(
            nn.RMSNorm(dim, elementwise_affine=False),
            MLP([dim, 4 * dim, final_dim * patch_h * patch_w]),
            Rearrange("b (h w) (f ph pw) -> b f (h ph) (w pw)", h=h, w=w, f=final_dim, ph=patch_h, pw=patch_w),
            nn.Conv2d(final_dim, c_out, kernel_size=3, padding=1),  # smooths the patch borders
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: b n d -> b c h w"""
        return self.net(x)


class ObsTokenizer(nn.Module):
    """Flat observation -> one token per field per history step, for cross-attention.

    `slices` = [(name, start, stop), ...] are the fields of ONE observation frame. The observation
    holds `n_obs_steps` such frames, oldest first.

    `freqs` > 0 adds Fourier features to each number x of a field before the linear layer:
    sin(2^k x) and cos(2^k x) for k = 0 .. freqs - 1 (Tancik et al. 2020,
    https://arxiv.org/abs/2006.10739). The observation is normalized, so x is about 1 in size. A
    linear layer on x alone makes a network slow to learn a function that changes much for a small
    change of x (for example: stop 1 cm before an object, where 1 cm is 0.01 of the range). With
    8 frequencies the fastest feature turns one radian for a change of 0.008.
    """

    def __init__(self, slices: list, n_obs_steps: int, dim: int, freqs: int = 0):
        super().__init__()
        self.slices = [(str(name), int(start), int(stop)) for name, start, stop in slices]
        self.n_obs_steps = n_obs_steps
        self.freqs = freqs
        width = 1 + 2 * freqs  # features for each number of a field
        self.embed = nn.ModuleDict({name: nn.Linear((stop - start) * width, dim) for name, start, stop in self.slices})
        self.token_embed = nn.Parameter(0.02 * torch.randn(n_obs_steps * len(self.slices), dim))
        self.register_buffer("bands", 2.0 ** torch.arange(freqs), persistent=False)  # freqs

    def features(self, x: torch.Tensor) -> torch.Tensor:
        """x: b d -> b (d * (1 + 2 * freqs)): x, then its sines, then its cosines."""
        if not self.freqs:
            return x
        angles = (x.unsqueeze(-1) * self.bands).flatten(1)  # b (d * freqs)
        return torch.cat([x, torch.sin(angles), torch.cos(angles)], dim=-1)

    def forward(self, obs: torch.Tensor) -> torch.Tensor:
        """obs: b (n_obs_steps * d_o) -> b k d, with k = n_obs_steps * n_fields"""
        frames = obs.view(obs.shape[0], self.n_obs_steps, -1)  # b s d_o
        tokens = [
            self.embed[name](self.features(frames[:, s, start:stop]))
            for s in range(self.n_obs_steps)
            for name, start, stop in self.slices
        ]
        return torch.stack(tokens, dim=1) + self.token_embed


class DiTLayer(nn.Module):
    """Self-attention -> (cross-attention) -> feedforward, modulated by AdaLN-zero.

    The conditioning vector `c` sets a scale, a bias and a residual gate for the self-attention
    and the feedforward. The zero init of the gates makes the layer the identity at the start.
    """

    def __init__(self, dim: int, heads: int, cross_attn: bool = False, dropout: float = 0.0, use_glu: bool = True):
        super().__init__()
        self.norm1 = nn.RMSNorm(dim, elementwise_affine=False)
        self.norm2 = nn.RMSNorm(dim, elementwise_affine=False)
        self.ada_ln = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), nn.Linear(dim, dim * 6))
        nn.init.zeros_(self.ada_ln[1].weight)
        nn.init.zeros_(self.ada_ln[1].bias)

        self.attn = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)

        # Cross-attention as in PixArt-alpha (https://arxiv.org/abs/2310.00426): not modulated,
        # zero-init output so that the layer ignores the conditioning tokens at the start.
        self.cross = None
        if cross_attn:
            self.norm_cross = nn.RMSNorm(dim, elementwise_affine=False)
            self.cross = nn.MultiheadAttention(dim, heads, batch_first=True, dropout=dropout)
            nn.init.zeros_(self.cross.out_proj.weight)
            nn.init.zeros_(self.cross.out_proj.bias)

        self.ff = GLU(dim) if use_glu else MLP([dim, 4 * dim, dim])

    def forward(self, x: torch.Tensor, c: torch.Tensor, cond_tokens: torch.Tensor | None = None) -> torch.Tensor:
        """
        Args:
            - x: b n d
            - c: b d (shared by all tokens) or b n d (one vector per token)
            - cond_tokens: b k d, necessary if the layer has cross-attention
        Returns:
            - x: b n d
        """
        c = self.ada_ln(c)
        if c.dim() == 2:
            c = c.unsqueeze(1)  # b 1 6d
        attn_scale, attn_bias, attn_gate, ff_scale, ff_bias, ff_gate = c.chunk(6, dim=-1)

        h = self.norm1(x) * (1 + attn_scale) + attn_bias
        x = x + attn_gate * self.attn(h, h, h, need_weights=False)[0]

        if self.cross is not None:
            x = x + self.cross(self.norm_cross(x), cond_tokens, cond_tokens, need_weights=False)[0]

        h = self.norm2(x) * (1 + ff_scale) + ff_bias
        return x + ff_gate * self.ff(h)


class DiffusionTransformer(nn.Module):
    """Stack of DiT layers with learned positional encodings."""

    def __init__(self, depth: int, n_tokens: int, dim: int, heads: int, **layer_kwargs):
        super().__init__()
        self.layers = nn.ModuleList([DiTLayer(dim, heads, **layer_kwargs) for _ in range(depth)])
        self.pos_encodings = nn.Parameter(torch.randn(n_tokens, dim))

    def forward(self, x: torch.Tensor, c: torch.Tensor, cond_tokens: torch.Tensor | None = None) -> torch.Tensor:
        """x: b n d, c: b d or b n d, cond_tokens: b k d -> b n d"""
        x = x + self.pos_encodings
        for layer in self.layers:
            x = layer(x, c, cond_tokens)
        return x
