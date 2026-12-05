import torch
import torch.nn as nn


class MLP(nn.Module):
    """Linear layers of widths `dims` with an activation between them.

    `zero_init` sets the last layer to zero, so that a residual branch starts as the identity.
    """

    def __init__(self, dims: list[int], activation: type[nn.Module] = nn.SiLU, zero_init: bool = False):
        super().__init__()
        layers = []
        for i in range(len(dims) - 1):
            layers.append(nn.Linear(dims[i], dims[i + 1]))
            if i < len(dims) - 2:
                layers.append(activation())
        self.net = nn.Sequential(*layers)
        if zero_init:
            nn.init.zeros_(self.net[-1].weight)
            nn.init.zeros_(self.net[-1].bias)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ... d_in -> ... d_out"""
        return self.net(x)


class GLU(nn.Module):
    """Gated linear unit feedforward (SwiGLU with the default SiLU gate)."""

    def __init__(self, dim: int, hidden_dim: int | None = None, activation: type[nn.Module] = nn.SiLU):
        super().__init__()
        hidden_dim = hidden_dim or int(4 * dim * 2 / 3)  # 2/3 rule: same parameter count as a 4x MLP
        self.fc = nn.Linear(dim, hidden_dim * 2)
        self.act = activation()
        self.proj = nn.Linear(hidden_dim, dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """x: ... d -> ... d"""
        value, gate = self.fc(x).chunk(2, dim=-1)
        return self.proj(value * self.act(gate))
