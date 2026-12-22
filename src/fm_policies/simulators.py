"""Differential equations of a trained model, and the integrators that sample from them.

An ODE or SDE wraps a network and adds guidance. A Simulator integrates it from noise (t=0) to
data (t=1) on a time grid `ts`, for example `torch.linspace(0, 1, num_steps + 1)`.

Based on Holderrieth & Erives, "An Introduction to Flow Matching and Diffusion Models" (2025),
https://arxiv.org/abs/2506.02070
"""

from abc import ABC, abstractmethod
from collections.abc import Callable

import torch
from tqdm import tqdm

from fm_policies.models import drops_obs
from fm_policies.paths import GaussianPath, MaskedDiscretePath, expand_t


def _composed(net, guidance_scale: float, *inputs, y, obs=None):
    """Guidance for a model with attributes (`y`: b Q), one term for each attribute that is given:
    out_null + w * sum_q (out_q - out_null), where pass q has only attribute q (Liu et al. 2022,
    https://arxiv.org/abs/2206.01714). It treats the attributes as independent given the sample,
    so it can ask for a combination of labels that the training data does not have. The usual
    guidance (`_guided`) has one pass with all given attributes together. The observation stays.
    """
    null = torch.as_tensor(net.null_label, device=y.device)  # Q
    given = [q for q in range(y.shape[1]) if (y[:, q] != null[q]).any()]
    alone = [null.expand_as(y)]  # the null pass, then one pass for each attribute alone
    for q in given:
        only = null.expand_as(y).clone()
        only[:, q] = y[:, q]
        alone.append(only)
    n = len(alone)
    cond = {"y": torch.cat(alone)}
    if obs is not None:
        cond["obs"] = torch.cat([obs] * n)
    out = net(*(torch.cat([v] * n) for v in inputs), **cond)
    assert not isinstance(out, tuple), "composed guidance: only for a model with one output"
    out_null, *parts = out.chunk(n)
    return out_null + guidance_scale * sum(part - out_null for part in parts)


def _guided(net, guidance_scale: float, *inputs, y=None, obs=None):
    """Network output with classifier-free guidance: (1 - w) out_null + w out_cond.

    The null pass has the null label in place of y. The observation stays, unless the model has a
    "no observation" token (`null_obs=True`); then the null pass drops the observation too.
    `inputs` are the positional inputs of the network (the state and the time). The output can be
    one tensor or a tuple of tensors.
    """
    cond = {k: v for k, v in (("y", y), ("obs", obs)) if v is not None}
    drop_y = y is not None and getattr(net, "null_label", None) is not None
    drop_obs = obs is not None and drops_obs(net)
    if guidance_scale == 1.0 or not (drop_y or drop_obs):  # one pass: no guidance, or nothing to drop
        return net(*inputs, **cond)

    # One pass of size 2b: the conditional inputs, then the null inputs.
    b = inputs[0].shape[0]
    cond = {k: torch.cat([v, v]) for k, v in cond.items()}
    if drop_y:
        cond["y"][b:] = torch.as_tensor(net.null_label, device=y.device)  # a number, or one for each attribute
    if drop_obs:
        cond["obs_drop"] = torch.arange(2 * b, device=obs.device) >= b
    out = net(*(torch.cat([v, v]) for v in inputs), **cond)

    def mix(o):
        out_cond, out_null = o.chunk(2)
        return (1 - guidance_scale) * out_null + guidance_scale * out_cond

    return tuple(mix(o) for o in out) if isinstance(out, tuple) else mix(out)


## Differential equations


class ODE(ABC):
    @abstractmethod
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor, **cond) -> torch.Tensor:
        """xt: b ..., t: b -> b ..."""


class SDE(ABC):
    @abstractmethod
    def drift_coefficient(self, xt: torch.Tensor, t: torch.Tensor, **cond) -> torch.Tensor:
        """xt: b ..., t: b -> b ..."""

    @abstractmethod
    def diffusion_coefficient(self, xt: torch.Tensor, t: torch.Tensor, **cond) -> torch.Tensor:
        """xt: b ..., t: b -> b 1 ... 1"""


class VectorFieldODE(ODE):
    """dx/dt = u_t(xt | y, obs), with classifier-free guidance (Ho & Salimans 2022,
    https://arxiv.org/abs/2207.12598): u = (1 - w) u_null + w u_cond.

    The null pass has `net.null_label` in place of y, and the same observation (see `_guided`).
    At w = 1, and for a model with nothing to drop, there is only one pass.
    """

    def __init__(self, net, guidance_scale: float = 1.0, compose: bool = False):
        self.net = net
        self.guidance_scale = guidance_scale
        self.compose = compose  # for a model with attributes: one guidance term for each (`_composed`)

    def drift_coefficient(self, xt, t, y=None, obs=None):
        if self.compose and y is not None and y.dim() == 2:
            return _composed(self.net, self.guidance_scale, xt, t, y=y, obs=obs)
        return _guided(self.net, self.guidance_scale, xt, t, y=y, obs=obs)


class InpaintODE(ODE):
    """Soft replacement inpainting: pulls a part of the sample to a known target.

    u = w u_t(xt | target) + (1 - w) u_base, with a weight w in [0, 1] for each element. At w = 1
    the element follows the noised path to the target, as in the imputation method of Song et al.
    2021 (https://arxiv.org/abs/2011.13456), here with one fixed noise sample.

    Weights between 0 and 1 are a heuristic blend, and its strength depends on the number of
    steps: with w = 0.5 the element moves 82 % of the way to the target in 10 Euler steps and
    98 % in 1000. It is not the guidance of Real-Time Chunking (see `policies.RTCPolicy`).

    Use it with the Euler simulators. The target field is singular at t = 1, where the second
    evaluation of `HeunSimulator` is.
    """

    def __init__(self, base: ODE, path: GaussianPath):
        self.base = base
        self.path = path
        self.target = None  # b ..., None switches the inpainting off
        self.weight = None  # broadcasts over the target

    def set_inpaint(self, target: torch.Tensor | None, weight: torch.Tensor | None):
        self.target, self.weight = target, weight

    def drift_coefficient(self, xt, t, **cond):
        u = self.base.drift_coefficient(xt, t, **cond)
        if self.target is None:
            return u
        u_target = self.path.conditional_vector_field(xt, self.target, t)
        return self.weight * u_target + (1 - self.weight) * u


class LangevinFlowSDE(SDE):
    """SDE with the same marginals p_t as the flow ODE:

        dX = [u_t(X) + (sigma_t^2 / 2) score_t(X)] dt + sigma_t dW

    The score comes from the vector field. This needs a Gaussian path with noise that is
    independent of the data, so it is not exact for a model trained with `ot_coupling`. The noise
    level is sigma_t = sigma * beta_t, which goes to zero at t = 1 where the score is singular.
    sigma = 0 gives the ODE.
    """

    def __init__(self, ode: ODE, path: GaussianPath, sigma: float = 1.0):
        self.ode = ode
        self.path = path
        self.sigma = sigma

    def diffusion_coefficient(self, xt, t, **cond):
        return expand_t(self.sigma * self.path.schedule.beta(t), xt)

    def drift_coefficient(self, xt, t, **cond):
        u = self.ode.drift_coefficient(xt, t, **cond)
        score = self.path.score_from_vector_field(u, xt, t)
        return u + 0.5 * self.diffusion_coefficient(xt, t) ** 2 * score


## Integrators


class Simulator(ABC):
    @abstractmethod
    def step(self, xt: torch.Tensor, t: torch.Tensor, h: torch.Tensor, **cond) -> torch.Tensor:
        """One step of size h (scalar) from time t. xt: b ..., t: b -> b ..."""

    @torch.no_grad()
    def simulate(
        self, x: torch.Tensor, ts: torch.Tensor, return_trajectory: bool = False, use_tqdm: bool = False, **cond
    ) -> torch.Tensor:
        """Integrates x: b ... along the time grid ts: nt.

        Returns the last state (b ...), or all states (b nt ...) with `return_trajectory`.
        """
        trajectory = [x]
        steps = range(len(ts) - 1)
        for i in tqdm(steps) if use_tqdm else steps:
            x = self.step(x, ts[i].expand(x.shape[0]), ts[i + 1] - ts[i], **cond)
            if return_trajectory:
                trajectory.append(x)
        return torch.stack(trajectory, dim=1) if return_trajectory else x


class EulerSimulator(Simulator):
    def __init__(self, ode: ODE):
        self.ode = ode

    def step(self, xt, t, h, **cond):
        return xt + h * self.ode.drift_coefficient(xt, t, **cond)


class HeunSimulator(Simulator):
    """Second-order integrator: two drift evaluations for each step."""

    def __init__(self, ode: ODE):
        self.ode = ode

    def step(self, xt, t, h, **cond):
        k1 = self.ode.drift_coefficient(xt, t, **cond)
        k2 = self.ode.drift_coefficient(xt + h * k1, t + h, **cond)
        return xt + 0.5 * h * (k1 + k2)


class EulerMaruyamaSimulator(Simulator):
    def __init__(self, sde: SDE):
        self.sde = sde

    def step(self, xt, t, h, **cond):
        drift = self.sde.drift_coefficient(xt, t, **cond)
        diffusion = self.sde.diffusion_coefficient(xt, t, **cond)
        return xt + h * drift + diffusion * torch.sqrt(h) * torch.randn_like(xt)


## Discrete flow matching


class MaskedDiscreteSimulator(Simulator):
    """Sampler of the masked discrete flow: starts from all-mask tokens and reveals them.

    At each step, a masked token is revealed with probability d_kappa_t h / (1 - kappa_t). Its
    value comes from the network prediction p(x1 | xt). A revealed token does not change again,
    unless remasking is on.

    Args:
        - guidance_scale: classifier-free guidance on the logits.
        - token_choice: "sample" draws the token from the prediction, "argmax" takes the most
          likely token.
        - temperature: divides the logits before the draw.
        - order: "random" reveals each masked token independently. This is the exact sampler for
          small steps: use several times more steps than tokens, because tokens that are revealed
          in the same step do not see each other. "confidence" reveals the most confident tokens
          first (MaskGIT, Chang et al. 2022, https://arxiv.org/abs/2202.04200). It gives clean
          samples with few steps, but less diverse ones.
        - remask_every: every this number of steps, the least confident revealed tokens are
          hidden and predicted again from the other tokens (0 = off). The fraction is
          `remask_fraction * (1 - t)` of the sequence.
        - logits_filter: optional `f(xt, logits) -> logits`, for example to set the logits of
          tokens that a grammar forbids to -inf.
    """

    def __init__(
        self,
        net,
        path: MaskedDiscretePath,
        guidance_scale: float = 1.0,
        token_choice: str = "sample",
        temperature: float = 1.0,
        order: str = "random",
        remask_every: int = 0,
        remask_fraction: float = 0.2,
        logits_filter: Callable | None = None,
    ):
        assert token_choice in ("sample", "argmax") and order in ("random", "confidence")
        self.net = net
        self.path = path
        self.guidance_scale = guidance_scale
        self.token_choice = token_choice
        self.temperature = temperature
        self.order = order
        self.remask_every = remask_every
        self.remask_fraction = remask_fraction
        self.logits_filter = logits_filter
        self.confidence = None  # b L, probability of each revealed token when it was chosen

    def choose(self, xt: torch.Tensor, logits: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Chosen clean token and its probability for each position. logits: b L S -> both b L."""
        logits = logits.float()
        if self.logits_filter is not None:
            logits = self.logits_filter(xt, logits)
        probs = torch.softmax(logits / self.temperature, dim=-1)
        if self.token_choice == "sample":
            x1 = torch.multinomial(probs.flatten(0, 1), 1).view(xt.shape)
        else:
            x1 = probs.argmax(dim=-1)
        return x1, probs.gather(-1, x1.unsqueeze(-1)).squeeze(-1)

    def reveal(self, xt: torch.Tensor, x1: torch.Tensor, confidence: torch.Tensor, t, h,
               resample: torch.Tensor | None = None) -> torch.Tensor:  # fmt: skip
        """Replaces a part of the masked tokens of xt, and the `resample` positions, by the tokens x1."""
        masked = xt == self.path.mask_index  # b L
        p_reveal = (self.path.d_kappa(t) * h / (1 - self.path.kappa(t))).clamp(0, 1).unsqueeze(-1)  # b 1

        if self.order == "random":
            reveal = masked & (torch.rand(xt.shape, device=xt.device) < p_reveal)
        else:
            # The number of masked tokens follows the schedule: (1 - kappa) L after this step.
            n_masked_after = ((1 - self.path.kappa(t + h)) * xt.shape[1]).round().unsqueeze(-1)  # b 1
            n_reveal = masked.sum(dim=-1, keepdim=True) - n_masked_after
            # rank 0 = the most confident masked position
            ranks = confidence.masked_fill(~masked, -1.0).argsort(dim=-1, descending=True).argsort(dim=-1)
            reveal = masked & (ranks < n_reveal)
        if resample is not None:
            reveal = reveal | resample

        self.confidence = torch.where(reveal, confidence, self.confidence)
        return torch.where(reveal, x1, xt)

    def least_confident(self, xt: torch.Tensor, t: torch.Tensor, step: int) -> torch.Tensor | None:
        """The revealed positions to predict again at this step (b L bool), or None."""
        n = int(self.remask_fraction * (1 - float(t[0])) * xt.shape[1])
        if not self.remask_every or step == 0 or step % self.remask_every or n == 0:
            return None
        masked = xt == self.path.mask_index
        ranks = self.confidence.masked_fill(masked, 2.0).argsort(dim=-1).argsort(dim=-1)  # 0 = least confident
        return ~masked & (ranks < n)

    def logits(self, xt: torch.Tensor, t: torch.Tensor, **cond) -> torch.Tensor:
        """b L S"""
        return _guided(self.net, self.guidance_scale, xt, t, **cond)

    def step(self, xt, t, h, resample: torch.Tensor | None = None, **cond):
        if self.confidence is None or self.confidence.shape != xt.shape:
            self.confidence = torch.zeros(xt.shape, device=xt.device)
        x_in = xt if resample is None else torch.where(resample, self.path.mask_index, xt)
        return self.reveal(xt, *self.choose(x_in, self.logits(x_in, t, **cond)), t, h, resample)

    @torch.no_grad()
    def simulate(self, x, ts, return_trajectory=False, use_tqdm=False, **cond):
        """x: b L (long), usually all mask tokens. See `Simulator.simulate`."""
        self.confidence = torch.zeros(x.shape, device=x.device)
        trajectory = [x]
        steps = range(len(ts) - 1)
        for i in tqdm(steps) if use_tqdm else steps:
            t = ts[i].expand(x.shape[0])
            x = self.step(x, t, ts[i + 1] - ts[i], self.least_confident(x, t, i), **cond)
            if return_trajectory:
                trajectory.append(x)

        # A grid that ends at t = 1 reveals all tokens. This covers grids that end before it.
        masked = x == self.path.mask_index
        if masked.any():
            x = torch.where(masked, self.choose(x, self.logits(x, ts[-1].expand(x.shape[0]), **cond))[0], x)
            if return_trajectory:
                trajectory[-1] = x
        return torch.stack(trajectory, dim=1) if return_trajectory else x


class HybridSimulator(MaskedDiscreteSimulator):
    """Joint sampler of a continuous sample and a token sequence from one hybrid network.

    The network gets both states and returns the vector field and the token logits. Each step is
    one Euler step on the continuous state and one reveal step on the tokens (the args of
    `MaskedDiscreteSimulator` apply). Method: see the reference in `models.HybridDiT`.
    """

    @torch.no_grad()
    def simulate(self, x: torch.Tensor, tokens: torch.Tensor, ts: torch.Tensor, x_fixed: bool = False,
                 tokens_fixed: bool = False, **cond) -> tuple[torch.Tensor, torch.Tensor]:  # fmt: skip
        """
        Args:
            - x: b T d_a noise, or the clean sample with `x_fixed`.
            - tokens: b L (long) mask tokens, or the clean tokens with `tokens_fixed`.
            - ts: nt time grid.
            - x_fixed / tokens_fixed: keep that part as given and generate only the other part.
        Returns:
            - x: b T d_a and tokens: b L.
        """
        self.confidence = torch.zeros(tokens.shape, device=tokens.device)
        ones = torch.ones(x.shape[0], device=x.device)
        for i in range(len(ts) - 1):
            t, h = ts[i].expand(x.shape[0]), ts[i + 1] - ts[i]
            resample = None if tokens_fixed else self.least_confident(tokens, t, i)
            tokens_in = tokens if resample is None else torch.where(resample, self.path.mask_index, tokens)
            t_c, t_d = (ones if x_fixed else t), (ones if tokens_fixed else t)  # a fixed part is at time 1
            u, logits = _guided(self.net, self.guidance_scale, x, tokens_in, t_c, t_d, **cond)
            if not x_fixed:
                x = x + h * u.float()
            if not tokens_fixed:
                tokens = self.reveal(tokens, *self.choose(tokens_in, logits), t, h, resample)

        # A grid that ends at t = 1 reveals all tokens. This covers grids that end before it.
        masked = tokens == self.path.mask_index
        if masked.any():
            t = ts[-1].expand(x.shape[0])
            logits = _guided(self.net, self.guidance_scale, x, tokens, ones if x_fixed else t, t, **cond)[1]
            tokens = torch.where(masked, self.choose(tokens, logits)[0], tokens)
        return x, tokens
