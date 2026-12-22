"""Closed-loop controllers around a trained chunk model.

A policy takes raw observations and returns physical actions, one control step at a time. It owns
the observation history, the sampling of action chunks and the replan schedule. All policies run
B environments in one batch; a single robot is B = 1.

    policy = RecedingPolicy(net, transform, n_action_exec=8)
    policy.reset()
    action = policy.step(raw_obs)   # {name: B d} in, {name: B d} out
"""

import copy
from time import perf_counter

import torch

from fm_policies.paths import GaussianPath, LinearPath
from fm_policies.simulators import EulerMaruyamaSimulator, EulerSimulator, InpaintODE, LangevinFlowSDE, VectorFieldODE


class RecedingPolicy:
    """Receding-horizon control: sample a chunk, execute `n_action_exec` actions, sample again.

    Args:
        - net: trained chunk model, for example `ChunkDiT`.
        - transform: the `ChunkTransform` of the training data.
        - batch_size: number of environments B.
        - n_action_exec: actions to execute from each chunk (default: the full chunk).
        - num_steps: integration steps for each chunk.
        - guidance_scale: classifier-free guidance weight on the label (1 = no guidance, one
          network pass). It also acts on the observation if the model has `null_obs=True`.
        - y: class label for all environments, or a (B,) tensor. None = no label.
        - compose: for a model with attributes, the guidance has one term for each given attribute
          (`simulators._composed`), not one term for all of them together. With `guidance_scale`
          1 and one given attribute it is equal to no guidance.
        - simulator: "ode" (Euler) or "sde" (Euler-Maruyama on `LangevinFlowSDE` with `sigma`).
        - path: the path of the training, `LinearPath()` by default.
        - profile: record the wall time of each replan in `replan_times` (synchronizes CUDA).
        - noise_scale: standard deviation of the start noise of a chunk (1 = as in the training).
          A value below 1 gives chunks nearer to the most probable one of a mode ("temperature");
          0 gives one fixed chunk for an observation. It is not a sample of the learned
          distribution any more: with several modes for one observation, 0 can give a chunk
          between two modes.

    Noise control: `set_next_x0` sets the noise of the next chunk, and `last_x0` is the noise of
    the current chunk. Override `_take_x0` to change how the noise is chosen.
    """

    def __init__(self, net, transform, *, batch_size: int = 1, n_action_exec: int | None = None,
                 num_steps: int = 10, guidance_scale: float = 1.0, y=None, simulator: str = "ode",
                 sigma: float = 1.0, path: GaussianPath | None = None, profile: bool = False,
                 noise_scale: float = 1.0, compose: bool = False):  # fmt: skip
        assert simulator in ("ode", "sde")
        self.net = net
        self.noise_scale = noise_scale
        self.device = next(net.parameters()).device
        self.transform = copy.deepcopy(transform).to(self.device)  # the copy leaves the dataset where it is
        self.batch_size = batch_size
        self.n_action_exec = n_action_exec or transform.T_chunk
        assert 1 <= self.n_action_exec <= transform.T_chunk
        self.path = path or LinearPath()
        self.profile = profile
        self.replan_times = []  # seconds

        self.ode = self._make_ode(VectorFieldODE(net, guidance_scale, compose))
        if simulator == "ode":
            self.simulator = EulerSimulator(self.ode)
        else:
            self.simulator = EulerMaruyamaSimulator(LangevinFlowSDE(self.ode, self.path, sigma))
        self.ts = torch.linspace(0, 1, num_steps + 1, device=self.device)
        self.set_y(y)
        self.reset()

    def _make_ode(self, ode):
        """Hook for subclasses that wrap the ODE."""
        return ode

    def set_y(self, y):
        """Class label for the next chunks: an int for all environments, a (B,) tensor, or None.
        For a model with attributes: (Q,) labels for all environments, or a (B, Q) tensor."""
        if y is not None:
            null = getattr(self.net, "null_label", None)
            shape = (self.batch_size, len(null)) if isinstance(null, tuple) else (self.batch_size,)
            y = torch.as_tensor(y, dtype=torch.long, device=self.device).expand(shape)
        self.y = y
        return self

    def reset(self, mask: torch.Tensor | None = None):
        """Starts a new episode in all environments, or only where the (B,) bool `mask` is True.

        A masked reset restarts the observation history of those environments. It is only valid at
        a replan step, because the next `step` then samples a new chunk for the full batch.
        """
        if mask is None:
            self._history = None  # B n_obs_steps d_o, oldest first
            self._chunk = None  # B T_chunk d_a, normalized
            self._k = 0  # control steps since the reset
            self._reset_mask = None
            self._next_x0 = None
            self.last_x0 = None  # B T_chunk d_a
            self._reference = None  # observed pose at the start of the current chunk (relative actions)
        else:
            assert self._k % self.n_action_exec == 0, "a masked reset is only valid at a replan step"
            mask = mask.to(self.device)
            self._reset_mask = mask if self._reset_mask is None else self._reset_mask | mask
        return self

    def new_noise(self, generator: torch.Generator | None = None) -> torch.Tensor:
        """Noise sample x0: B T_chunk d_a."""
        shape = (self.batch_size, self.transform.T_chunk, self.transform.d_action)
        return self.noise_scale * torch.randn(shape, device=self.device, generator=generator)

    def set_next_x0(self, x0: torch.Tensor):
        """Sets the noise of the next chunk (used one time)."""
        self._next_x0 = x0.to(self.device)
        return self

    def _take_x0(self) -> torch.Tensor:
        x0 = self._next_x0 if self._next_x0 is not None else self.new_noise()
        self._next_x0 = None
        self.last_x0 = x0
        return x0

    def _observe(self, raw_obs: dict):
        """Adds one observation frame to the history. The first frame fills the full history."""
        frame = self.transform.normalize_obs(raw_obs).to(self.device).view(self.batch_size, -1)  # B d_o
        if self._history is None:
            self._history = frame[:, None].repeat(1, self.transform.n_obs_steps, 1)
        else:
            self._history = torch.cat([self._history[:, 1:], frame[:, None]], dim=1)
        if self._reset_mask is not None:
            self._history[self._reset_mask] = frame[self._reset_mask, None]

    def _sample_chunk(self) -> torch.Tensor:
        """Integrates from noise to a normalized action chunk B T_chunk d_a."""
        return self.simulator.simulate(self._take_x0(), self.ts, y=self.y, obs=self._history.flatten(1))

    def _plan(self) -> torch.Tensor:
        """`_sample_chunk` with the optional profile."""
        if not self.profile:
            return self._sample_chunk()
        start = self._now()
        chunk = self._sample_chunk()
        self.replan_times.append(self._now() - start)
        return chunk

    def _now(self) -> float:
        if self.device.type == "cuda":
            torch.cuda.synchronize()
        return perf_counter()

    @torch.no_grad()
    def step(self, raw_obs: dict) -> dict:
        """One control step.

        Args:
            - raw_obs: {name: B d_raw} physical observations (tensors or arrays), with all the
              observation fields of the transform.
        Returns:
            - {name: B d_raw} physical actions (tensors on the device of the transform). They are
              absolute, also if the model works with relative actions.
        """
        self._observe(raw_obs)
        i = self._k % self.n_action_exec
        if i == 0:
            self._previous_reference = self._reference
            self._reference = self.transform.reference(raw_obs, self.batch_size)
            self._chunk = self._plan()
            self._reset_mask = None
        self._k += 1
        return self._physical(self._chunk[:, i])

    def _physical(self, action: torch.Tensor) -> dict:
        """Model actions B ... d_a -> absolute physical actions {name: B ... d_raw}."""
        return self.transform.to_absolute(self.transform.denormalize_action(action), self._reference)

    def plan(self) -> dict:
        """The current chunk as physical actions {name: B T_chunk d_raw}, for example for plots."""
        return self._physical(self._chunk)


def soft_mask(T_chunk: int, n_action_exec: int, inference_delay: int, decay: str = "linear") -> torch.Tensor:
    """Weight in [0, 1] of the previous plan for each index of a new chunk. Returns (T_chunk,).

    The first `inference_delay` indices have weight 1 (those actions execute before the new chunk
    is ready). The weight then goes down to 0 at the end of the overlap with the previous chunk,
    index T_chunk - n_action_exec. "exp" is the decay of Real-Time Chunking (Black et al. 2025,
    https://arxiv.org/abs/2506.07339, Eq. 5).
    """
    overlap = T_chunk - n_action_exec
    assert decay in ("linear", "exp") and inference_delay <= overlap, "the overlap must cover the delay"
    i = torch.arange(T_chunk, dtype=torch.float32)
    c = ((overlap - i) / (overlap - inference_delay + 1)).clamp(0, 1)
    weight = c * torch.expm1(c) / (torch.e - 1) if decay == "exp" else c
    weight[:inference_delay] = 1.0
    return weight


class RTCPolicy(RecedingPolicy):
    """Receding-horizon control where each new chunk agrees with the previous one.

    It uses the scheme of Real-Time Chunking (Black et al. 2025, https://arxiv.org/abs/2506.07339):
    the new chunk is an inpainting problem, with the part of the previous chunk that is not yet
    executed as the known target and a soft mask as the weight (`soft_mask`).

    `guidance="blend"` solves the inpainting with `InpaintODE` (soft replacement). This is simpler
    than the guidance of the paper, which uses a vector-Jacobian product of the network.

    Args:
        - inference_delay: number of first actions with weight 1.
        - decay: shape of the soft mask, "linear" or "exp".
    """

    def __init__(self, net, transform, *, inference_delay: int = 1, decay: str = "linear",
                 guidance: str = "blend", **kwargs):  # fmt: skip
        assert guidance == "blend", "only the blend guidance is available"
        super().__init__(net, transform, **kwargs)
        weight = soft_mask(transform.T_chunk, self.n_action_exec, inference_delay, decay)
        self._weight = weight.to(self.device).view(1, -1, 1)  # 1 T_chunk 1

    def _make_ode(self, ode):
        return InpaintODE(ode, self.path)

    def reset(self, mask: torch.Tensor | None = None):
        super().reset(mask)
        if mask is None:
            self._valid = torch.zeros(self.batch_size, dtype=torch.bool, device=self.device)
        else:
            self._valid = self._valid & ~mask.to(self.device)  # the previous chunk is from the old episode
        return self

    def _sample_chunk(self) -> torch.Tensor:
        if not self._valid.any():
            self.ode.set_inpaint(None, None)
            self._valid[:] = True
            return super()._sample_chunk()
        # Previous chunk moved to the time of the new one. The tail has weight 0.
        target = torch.roll(self._chunk, -self.n_action_exec, dims=1)
        if self.transform.relative:  # express it relative to the new start pose
            target = self.transform.rebase(target, self._previous_reference, self._reference)
        weight = self._weight * self._valid.view(-1, 1, 1)
        self.ode.set_inpaint(target, weight)
        self._valid[:] = True
        # The ODE reaches the target exactly where the weight is 1. The SDE adds noise there.
        return torch.where(weight == 1, target, super()._sample_chunk())


class EnsemblePolicy(RecedingPolicy):
    """Temporal ensemble (ACT, Zhao et al. 2023, https://arxiv.org/abs/2304.13705).

    It samples a chunk at each control step. The action is the weighted mean of what all the
    chunks of the last T_chunk steps predict for the current step, with weight exp(-m i), where
    i = 0 is the oldest chunk. `m = 0` is the plain mean, which is the smoothest. A larger `m`
    gives more weight to the old chunks, so the policy reacts later to a new observation.
    """

    def __init__(self, net, transform, *, m: float = 0.1, **kwargs):
        assert not transform.relative, "the ensemble policy needs absolute actions"
        self.m = m
        super().__init__(net, transform, n_action_exec=1, **kwargs)

    def reset(self, mask: torch.Tensor | None = None):
        assert mask is None, "the ensemble policy has no masked reset"
        self._chunks = []  # the last chunks, oldest first
        return super().reset()

    @torch.no_grad()
    def step(self, raw_obs: dict) -> dict:
        self._observe(raw_obs)
        self._chunk = self._plan()
        self._chunks = (self._chunks + [self._chunk])[-self.transform.T_chunk :]
        n = len(self._chunks)
        # The chunk of `age` steps ago predicts the current step at its index `age`.
        predictions = torch.stack([chunk[:, n - 1 - i] for i, chunk in enumerate(self._chunks)])  # n B d_a
        weights = torch.exp(-self.m * torch.arange(n, device=self.device))
        action = (weights.view(-1, 1, 1) * predictions).sum(dim=0) / weights.sum()
        self._k += 1
        return self.transform.denormalize_action(action)
