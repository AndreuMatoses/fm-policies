"""Networks that the trainers and the simulators use.

All continuous models have the same interface: `model(xt, t, y=None, obs=None)` returns the vector
field u_t(xt | y, obs) with the shape of xt. `DiscreteDiT` returns token logits instead, and
`HybridDiT` returns both.

The two conditioning inputs:
    - `y` is a discrete class label, b (long): what to do (a skill, a digit, a motion style).
    - `obs` is a continuous observation vector, b d_o: the situation (robot state, object poses).
A model can use one of them, both, or none.

Classifier-free guidance (CFG) needs a model that also works without a conditioning input. The
library drops only the label for this. The observation is always given.
    - A model built with `num_classes=K` accepts labels 0..K-1 and keeps one more embedding for the
      null label `model.null_label = K`. `y=None` means the null label.
    - A model built with `num_classes=(K_1, ..., K_Q)` gets Q labels for each sample, `y`: b Q
      (long), one for each attribute (a question with K_q answers). Each attribute alone can have
      its null label K_q ("not given"), and `model.null_label = (K_1, ..., K_Q)`. Each attribute is
      one cross-attention token: the sum of a learned vector of the attribute and one of its label.
    - A model built with `null_obs=True` also learns a "no observation" token. The trainer and
      the guidance then drop the observation too, with the mask `obs_drop` (b, bool).
"""

import torch
import torch.nn as nn

from fm_policies.networks.dit import Depatchifier, DiffusionTransformer, FourierEncoder, ObsTokenizer, Patchifier
from fm_policies.networks.mlp import MLP


class Conditioner(nn.Module):
    """Turns the flow time, the class label and the observation into the two conditioning inputs
    of the DiT layers: one vector for AdaLN and optional tokens for cross-attention.

    Args:
        - num_classes: number of class labels K (None = no label), or a sequence (K_1, ..., K_Q)
          for Q attributes with a label each (see the module docstring). The attributes are
          always cross-attention tokens.
        - obs_dim: dimension of the flat observation, `n_obs_steps` frames (None = no observation).
        - obs_mode: "xattn" makes one token per field per history step (`ObsTokenizer`), which
          keeps the structure of a large observation. "adaln" squeezes the observation into the
          AdaLN vector with an MLP.
        - obs_slices: fields of one observation frame, [(name, start, stop), ...]. The default is
          one token for each frame.
        - time_mode: "adaln" puts the time and the label into the AdaLN vector. This is the usual
          choice (DiT, https://arxiv.org/abs/2212.09748; DiT-Block Policy,
          https://arxiv.org/abs/2410.10088). "token" makes them cross-attention tokens, as in the
          transformer of Diffusion Policy (https://arxiv.org/abs/2303.04137).
        - null_obs: learn a "no observation" token, which replaces the observation of the samples
          in `obs_drop`. Guidance can then also drop the observation (see the module docstring).
        - n_times: number of flow times (`HybridDiT` has two).
    """

    def __init__(self, dim: int, num_classes: int | None = None, obs_dim: int | None = None, obs_mode: str = "xattn",
                 obs_slices: list | None = None, n_obs_steps: int = 1, time_mode: str = "adaln",
                 null_obs: bool = False, n_times: int = 1):  # fmt: skip
        super().__init__()
        assert obs_mode in ("xattn", "adaln") and time_mode in ("adaln", "token")
        self.dim, self.obs_dim, self.time_mode = dim, obs_dim, time_mode
        self.time_embedder = FourierEncoder(dim)
        self.attributes = num_classes is not None and not isinstance(num_classes, int)
        if self.attributes:
            # one table for all attributes: K_q + 1 rows for attribute q (the last one: "not given")
            self.null_label = tuple(int(k) for k in num_classes)
            rows = [k + 1 for k in self.null_label]
            offsets = [sum(rows[:q]) for q in range(len(rows))]
            self.register_buffer("y_offset", torch.tensor(offsets), persistent=False)
            self.y_embedder = nn.Embedding(sum(rows), dim)
            self.y_type = nn.Parameter(0.02 * torch.randn(len(rows), dim))
        else:
            self.null_label = num_classes
            self.y_embedder = nn.Embedding(num_classes + 1, dim) if num_classes is not None else None
        self.time_type = nn.Parameter(0.02 * torch.randn(n_times, dim)) if time_mode == "token" else None

        self.obs_embedder = self.obs_tokenizer = None
        if obs_dim is not None and obs_mode == "adaln":
            self.obs_embedder = MLP([obs_dim, dim, dim])
        elif obs_dim is not None:
            slices = obs_slices or [("obs", 0, obs_dim // n_obs_steps)]
            self.obs_tokenizer = ObsTokenizer(slices, n_obs_steps, dim)
        self.null_obs = nn.Parameter(0.02 * torch.randn(dim)) if null_obs else None
        self.has_tokens = self.obs_tokenizer is not None or time_mode == "token" or self.attributes

    def _null(self, t: torch.Tensor, y, obs, obs_drop):
        """Replaces a missing label by the null label, and a missing observation by "all dropped"."""
        if y is None and self.attributes:
            y = torch.tensor(self.null_label, device=t.device).expand(t.shape[0], -1)
        elif y is None and self.y_embedder is not None:
            y = torch.full_like(t, self.null_label, dtype=torch.long)
        if obs is None and self.obs_dim is not None:
            obs = torch.zeros(t.shape[0], self.obs_dim, device=t.device)
            obs_drop = torch.ones(t.shape[0], dtype=torch.bool, device=t.device)
        return y, obs, obs_drop

    def _drop(self, embedded: torch.Tensor, obs_drop: torch.Tensor | None) -> torch.Tensor:
        """Puts the "no observation" token in place of the embedded observation (b ... d) of the dropped samples."""
        if self.null_obs is None or obs_drop is None:
            return embedded
        return torch.where(obs_drop.view(-1, *[1] * (embedded.dim() - 1)), self.null_obs.to(embedded.dtype), embedded)

    def vector(self, t: torch.Tensor, y: torch.Tensor | None = None, obs: torch.Tensor | None = None,
               obs_drop: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """AdaLN vector. t: b, y: b (long), obs: b d_o, obs_drop: b (bool) -> c: b d"""
        y, obs, obs_drop = self._null(t, y, obs, obs_drop)
        c = torch.zeros(t.shape[0], self.dim, device=t.device)
        if self.time_mode == "adaln":
            c = c + self.time_embedder(t)
            if self.y_embedder is not None and not self.attributes:
                c = c + self.y_embedder(y)
        if self.obs_embedder is not None:
            c = c + self._drop(self.obs_embedder(obs), obs_drop)
        return c

    def tokens(self, times: list[torch.Tensor], y: torch.Tensor | None = None, obs: torch.Tensor | None = None,
               obs_drop: torch.Tensor | None = None) -> torch.Tensor | None:  # fmt: skip
        """Cross-attention tokens b k d, or None if `has_tokens` is False. times: list of b."""
        y, obs, obs_drop = self._null(times[0], y, obs, obs_drop)
        tokens = []
        if self.obs_tokenizer is not None:
            tokens.append(self._drop(self.obs_tokenizer(obs), obs_drop))  # b k d
        if self.time_mode == "token":
            tokens.append(torch.stack([self.time_embedder(t) for t in times], dim=1) + self.time_type)  # b n_times d
            if self.y_embedder is not None and not self.attributes:
                tokens.append(self.y_embedder(y)[:, None])  # b 1 d
        if self.attributes:
            tokens.append(self.y_embedder(y + self.y_offset) + self.y_type)  # b Q d
        return torch.cat(tokens, dim=1) if tokens else None


def drops_obs(model) -> bool:
    """True if the model has a "no observation" token, so that guidance also drops the observation."""
    return getattr(getattr(model, "conditioner", None), "null_obs", None) is not None


class MLPVectorField(nn.Module):
    """MLP vector field for low-dimension data, with an optional class label."""

    def __init__(self, dim: int, hidden_dim: int = 256, num_classes: int | None = None, class_dim: int = 16):
        super().__init__()
        self.null_label = num_classes
        self.y_embedder = nn.Embedding(num_classes + 1, class_dim) if num_classes is not None else None
        in_dim = dim + 1 + (class_dim if num_classes is not None else 0)
        self.mlp = MLP([in_dim, hidden_dim, hidden_dim, dim])

    def forward(self, xt: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """xt: b d, t: b, y: b (long) -> u: b d"""
        inputs = [xt, t.unsqueeze(-1)]
        if self.y_embedder is not None:
            if y is None:
                y = torch.full_like(t, self.null_label, dtype=torch.long)
            inputs.append(self.y_embedder(y))
        return self.mlp(torch.cat(inputs, dim=-1))


class DiTVectorField(nn.Module):
    """DiT vector field for images."""

    def __init__(
        self,
        img_size: int | tuple[int, int],
        patch_size: int | tuple[int, int],
        channels: int = 1,
        dim: int = 256,
        depth: int = 4,
        heads: int = 8,
        num_classes: int | None = None,
        final_dim: int = 10,
    ):
        super().__init__()
        self.null_label = num_classes
        self.conditioner = Conditioner(dim, num_classes)
        self.patchifier = Patchifier(img_size, patch_size, channels, dim)
        self.dit = DiffusionTransformer(depth, self.patchifier.n_tokens, dim, heads)
        self.depatchifier = Depatchifier(img_size, patch_size, dim, final_dim, channels)

    def forward(self, xt: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None) -> torch.Tensor:
        """xt: b c h w, t: b, y: b (long) -> u: b c h w"""
        x = self.patchifier(xt)  # b n d
        x = self.dit(x, self.conditioner.vector(t, y))
        return self.depatchifier(x)


class ChunkDiT(nn.Module):
    """DiT vector field for action chunks, with one token for each time step.

    `conditioning` are the arguments of `Conditioner`: `num_classes`, `obs_dim`, `obs_mode`,
    `obs_slices`, `n_obs_steps`, `time_mode`, `null_obs`. By default the layers cross-attend to the
    observation tokens, and the time goes through AdaLN.
    """

    def __init__(self, T_chunk: int, d_action: int, dim: int = 256, depth: int = 4, heads: int = 8,
                 dropout: float = 0.0, **conditioning):  # fmt: skip
        super().__init__()
        self.conditioner = Conditioner(dim, **conditioning)
        self.null_label = self.conditioner.null_label
        self.in_proj = nn.Linear(d_action, dim)
        self.dit = DiffusionTransformer(
            depth, T_chunk, dim, heads, cross_attn=self.conditioner.has_tokens, dropout=dropout
        )
        self.out_proj = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), MLP([dim, 4 * dim, d_action]))

    def forward(self, xt: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None,
                obs: torch.Tensor | None = None, obs_drop: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """xt: b T d_a, t: b, y: b (long) or b Q, obs: b d_o, obs_drop: b (bool) -> u: b T d_a"""
        cond = (y, obs, obs_drop)
        x = self.in_proj(xt)  # b T d
        x = self.dit(x, self.conditioner.vector(t, *cond), self.conditioner.tokens([t], *cond))
        return self.out_proj(x)


class DiscreteDiT(nn.Module):
    """DiT denoiser for discrete flow matching: tokens in, logits of the clean tokens out.

    The vocabulary has S data tokens 0..S-1. One more input embedding, `mask_index = S`, is kept
    for the mask token of `MaskedDiscretePath`. The output has no logit for it.
    `conditioning` are the arguments of `Conditioner`.
    """

    def __init__(self, seq_len: int, vocab_size: int, dim: int = 256, depth: int = 4, heads: int = 8,
                 **conditioning):  # fmt: skip
        super().__init__()
        self.conditioner = Conditioner(dim, **conditioning)
        self.null_label = self.conditioner.null_label
        self.mask_index = vocab_size
        self.tok_embed = nn.Embedding(vocab_size + 1, dim)
        self.dit = DiffusionTransformer(depth, seq_len, dim, heads, cross_attn=self.conditioner.has_tokens)
        self.head = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), nn.Linear(dim, vocab_size))

    def forward(self, xt: torch.Tensor, t: torch.Tensor, y: torch.Tensor | None = None,
                obs: torch.Tensor | None = None, obs_drop: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """xt: b L (long), t: b, y: b (long), obs: b d_o, obs_drop: b (bool) -> logits: b L S"""
        cond = (y, obs, obs_drop)
        x = self.tok_embed(xt)  # b L d
        x = self.dit(x, self.conditioner.vector(t, *cond), self.conditioner.tokens([t], *cond))
        return self.head(x)


class HybridDiT(nn.Module):
    """One DiT for a continuous chunk and a token sequence (hybrid flow matching).

    The two parts are two groups of tokens in the same transformer, so each part attends to the
    other. Each group has its own flow time: `t` for the chunk tokens and `t_d` for the sequence
    tokens. With independent times in training, the model can also generate one part when the
    other is given (see `HybridSimulator`). `conditioning` are the arguments of `Conditioner`.

    Redondo Garcia, Matoses Gimenez and Alonso-Mora, "Learning Task and Motion Plans from Real
    Demonstrations with Hybrid Flow Matching" (2026), https://arxiv.org/abs/2610.04771
    """

    def __init__(self, T_chunk: int, d_action: int, seq_len: int, vocab_size: int, dim: int = 256, depth: int = 4,
                 heads: int = 8, dropout: float = 0.0, **conditioning):  # fmt: skip
        super().__init__()
        self.conditioner = Conditioner(dim, n_times=2, **conditioning)
        self.null_label = self.conditioner.null_label
        self.mask_index = vocab_size
        self.in_proj = nn.Linear(d_action, dim)
        self.tok_embed = nn.Embedding(vocab_size + 1, dim)
        self.type_embed = nn.Parameter(0.02 * torch.randn(2, dim))  # chunk tokens, sequence tokens
        self.dit = DiffusionTransformer(
            depth, T_chunk + seq_len, dim, heads, cross_attn=self.conditioner.has_tokens, dropout=dropout
        )
        self.out_proj = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), MLP([dim, 4 * dim, d_action]))
        self.head = nn.Sequential(nn.RMSNorm(dim, elementwise_affine=False), nn.Linear(dim, vocab_size))

    def forward(
        self,
        xt: torch.Tensor,
        tokens: torch.Tensor,
        t: torch.Tensor,
        t_d: torch.Tensor,
        y: torch.Tensor | None = None,
        obs: torch.Tensor | None = None,
        obs_drop: torch.Tensor | None = None,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        """xt: b T d_a, tokens: b L (long), t: b, t_d: b -> u: b T d_a, logits: b L S"""
        T, L, cond = xt.shape[1], tokens.shape[1], (y, obs, obs_drop)
        x = torch.cat([self.in_proj(xt) + self.type_embed[0], self.tok_embed(tokens) + self.type_embed[1]], dim=1)
        # With the time in AdaLN, each group is modulated by its own time.
        c = torch.cat(
            [self.conditioner.vector(t, *cond)[:, None].expand(-1, T, -1),
             self.conditioner.vector(t_d, *cond)[:, None].expand(-1, L, -1)], dim=1
        )  # b (T + L) d  # fmt: skip
        x = self.dit(x, c, self.conditioner.tokens([t, t_d], *cond))
        return self.out_proj(x[:, :T]), self.head(x[:, T:])
