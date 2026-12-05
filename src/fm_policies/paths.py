"""Probability paths between noise (t=0) and data (t=1).

Convention: x0 is noise, x1 is data, xt is the state at flow time t. Diffusion papers use the
opposite index (x0 = data).

Based on Holderrieth & Erives, "An Introduction to Flow Matching and Diffusion Models" (2025),
https://arxiv.org/abs/2506.02070
"""

import math
from abc import ABC, abstractmethod

import torch


def expand_t(t: torch.Tensor, x: torch.Tensor) -> torch.Tensor:
    """t: b -> b 1 ... 1, so that it broadcasts over x: b ..."""
    return t.view(-1, *([1] * (x.dim() - 1)))


def ot_pair(x0: torch.Tensor, x1: torch.Tensor) -> torch.Tensor:
    """Minibatch optimal transport pairing (OT-CFM, Tong et al. 2023, https://arxiv.org/abs/2302.00482).

    Returns the noise batch x0 in the order that has the minimum total squared distance to the data
    batch x1 (x0[i] is paired with x1[i]). The paths then cross less, which makes the flow straighter.

    With conditioning (y, obs), the pairing makes the noise of a sample depend on its condition.
    Sampling from independent noise then does not match the training exactly. The pairing also
    makes the noise depend on the data, so `score_from_vector_field` and the SDE sampler are not
    exact for a model trained with it.
    """
    from scipy.optimize import linear_sum_assignment

    cost = torch.cdist(x1.flatten(1).float(), x0.flatten(1).float()) ** 2  # b b, data rows and noise columns
    _, columns = linear_sum_assignment(cost.cpu().numpy())
    return x0[torch.as_tensor(columns, device=x0.device)]


## Schedules


class Schedule(ABC):
    """Coefficients of a Gaussian path xt = alpha_t x1 + beta_t x0.

    Boundary conditions: alpha_0 = beta_1 = 0 and alpha_1 = beta_0 = 1. All methods map t: b -> b.
    """

    @abstractmethod
    def alpha(self, t: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def beta(self, t: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def d_alpha(self, t: torch.Tensor) -> torch.Tensor: ...

    @abstractmethod
    def d_beta(self, t: torch.Tensor) -> torch.Tensor: ...


class LinearSchedule(Schedule):
    """alpha_t = t, beta_t = 1 - t (the straight "rectified flow" path)."""

    def alpha(self, t):
        return t

    def beta(self, t):
        return 1 - t

    def d_alpha(self, t):
        return torch.ones_like(t)

    def d_beta(self, t):
        return -torch.ones_like(t)


class CosineSchedule(Schedule):
    """alpha_t = sin(pi t / 2), beta_t = cos(pi t / 2) (variance preserving)."""

    def alpha(self, t):
        return torch.sin(0.5 * math.pi * t)

    def beta(self, t):
        return torch.cos(0.5 * math.pi * t)

    def d_alpha(self, t):
        return 0.5 * math.pi * torch.cos(0.5 * math.pi * t)

    def d_beta(self, t):
        return -0.5 * math.pi * torch.sin(0.5 * math.pi * t)


## Continuous paths


class GaussianPath:
    """Gaussian conditional path p_t(x | x1) = N(alpha_t x1, beta_t^2 I), with x0 ~ N(0, I).

    Shapes: x0, x1, xt, u: b ... and t: b.
    """

    def __init__(self, schedule: Schedule | None = None):
        self.schedule = schedule or LinearSchedule()

    def _coefficients(self, t: torch.Tensor, x: torch.Tensor):
        """alpha_t, beta_t, d/dt alpha_t, d/dt beta_t, each b 1 ... 1."""
        s = self.schedule
        return tuple(expand_t(c, x) for c in (s.alpha(t), s.beta(t), s.d_alpha(t), s.d_beta(t)))

    def sample_x0(self, x1: torch.Tensor) -> torch.Tensor:
        """Noise sample with the shape of x1. Override it to change the noise-data pairing."""
        return torch.randn_like(x1)

    def sample_xt(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """xt = alpha_t x1 + beta_t x0."""
        alpha, beta, _, _ = self._coefficients(t, x1)
        return alpha * x1 + beta * x0

    def target(self, x0: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Training target: the conditional vector field at xt = sample_xt(x0, x1, t).

        u_t(xt | x1) = d_alpha_t x1 + d_beta_t x0. For the linear schedule this is x1 - x0.
        """
        _, _, d_alpha, d_beta = self._coefficients(t, x1)
        return d_alpha * x1 + d_beta * x0

    def conditional_vector_field(self, xt: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """u_t(xt | x1) for any xt. Singular at t = 1, where beta_t = 0."""
        alpha, beta, d_alpha, d_beta = self._coefficients(t, xt)
        return (d_alpha - d_beta / beta * alpha) * x1 + d_beta / beta * xt

    def conditional_score(self, xt: torch.Tensor, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Score of p_t(xt | x1). Singular at t = 1."""
        alpha, beta, _, _ = self._coefficients(t, xt)
        return (alpha * x1 - xt) / beta**2

    def score_from_vector_field(self, u: torch.Tensor, xt: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        """Marginal score from the marginal vector field u = u_t(xt). Singular at t = 1.

        For the linear schedule this is (t u - xt) / (1 - t).
        """
        alpha, beta, d_alpha, d_beta = self._coefficients(t, xt)
        return (alpha * u - d_alpha * xt) / (beta**2 * d_alpha - alpha * d_beta * beta)


class LinearPath(GaussianPath):
    """xt = (1 - t) x0 + t x1, with target x1 - x0. The default path for the policies."""

    def __init__(self):
        super().__init__(LinearSchedule())


## Discrete paths


class MaskedDiscretePath:
    """Masked path for discrete flow matching (Gat et al. 2024, https://arxiv.org/abs/2407.15595).

    Each token is independently its data value with probability kappa_t, else the mask token:
    p_t(x | x1) = kappa_t delta_{x1}(x) + (1 - kappa_t) delta_{mask}(x), with kappa_0 = 0, kappa_1 = 1.
    Data tokens are 0..S-1 and the mask token is S.

    Shapes: x1, xt: b L (long) and t: b.
    """

    def __init__(self, mask_index: int):
        self.mask_index = mask_index

    def kappa(self, t: torch.Tensor) -> torch.Tensor:
        return t

    def d_kappa(self, t: torch.Tensor) -> torch.Tensor:
        return torch.ones_like(t)

    def sample_xt(self, x1: torch.Tensor, t: torch.Tensor) -> torch.Tensor:
        unmask = torch.rand(x1.shape, device=x1.device) < self.kappa(t).unsqueeze(-1)  # b L
        return torch.where(unmask, x1, self.mask_index)
