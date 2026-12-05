"""Synthetic data for the examples and the tests."""

import math

import torch

from fm_policies.data.samplers import DataSampler


class GMM(DataSampler):
    """Gaussian mixture with isotropic modes. The label is the mode index.

    Batch: "x1": b d, "y": b.
    """

    def __init__(self, means: torch.Tensor, stds: torch.Tensor, weights: torch.Tensor | None = None):
        super().__init__()
        self.num_classes = len(means)
        self._buffer("means", means)  # K d
        self._buffer("stds", stds)  # K
        self._buffer("weights", torch.ones(len(means)) if weights is None else weights)  # K

    def sample(self, num_samples: int) -> dict:
        y = torch.multinomial(self.weights, num_samples, replacement=True)  # b
        x1 = self.means[y] + self.stds[y, None] * torch.randn(num_samples, self.means.shape[1], device=y.device)
        return {"x1": x1, "y": y}


def _start_goal(bounds: tuple[float, float], min_dist: float = 5.0):
    """Random start and goal points in the square `bounds`, with a minimum distance."""
    while True:
        start, goal = torch.empty(2, 2).uniform_(*bounds)
        if torch.dist(start, goal) >= min_dist:
            return start, goal


def _place(along: torch.Tensor, across: torch.Tensor, start: torch.Tensor, goal: torch.Tensor) -> torch.Tensor:
    """Maps a curve in the frame of the start-goal line to the world frame. Returns (T, 2)."""
    direction = (goal - start) / torch.dist(start, goal)
    normal = torch.stack([-direction[1], direction[0]])
    return start + along[:, None] * direction + across[:, None] * normal


def make_trajectories(kind: str, num_samples: int, num_steps: int, bounds: tuple[float, float] = (-10.0, 10.0),
                      freq: float = 5.0, amp: float = 1.0, turns: float = 3.0) -> list[torch.Tensor]:  # fmt: skip
    """2D trajectories (num_steps, 2) between random start and goal points.

    `kind` sets the shape of the motion around the straight line: "sin", "square" or "spiral".
    All shapes have zero offset at the start and at the goal.
    """
    assert kind in ("sin", "square", "spiral")
    s = torch.linspace(0, 1, num_steps)  # progress along the line
    envelope = torch.sin(math.pi * s)
    trajectories = []
    for _ in range(num_samples):
        start, goal = _start_goal(bounds)
        along = torch.dist(start, goal) * s
        if kind == "sin":
            across = amp * envelope * torch.sin(2 * math.pi * freq * s)
        elif kind == "square":
            across = amp * envelope * torch.sign(torch.sin(2 * math.pi * freq * s))
        else:
            radius = envelope * torch.empty(1).uniform_(0.5, 2.0)
            sign = 1.0 if torch.rand(1) < 0.5 else -1.0
            angle = sign * (2 * math.pi * turns * s + 2 * math.pi * torch.rand(1))
            along, across = along + radius * torch.cos(angle), radius * torch.sin(angle)
        trajectories.append(_place(along, across, start, goal))
    return trajectories


def point_robot_episodes(trajectories: list[list[torch.Tensor]]) -> list[dict]:
    """Episodes of a 2D point robot that follows the trajectories (see `fm_policies.data.chunks`).

    `trajectories[label][i]` is one trajectory (T, 2). The observation is the state and the goal
    (the last state). The action is the next state.
    """
    return [
        {"obs": {"state": traj, "goal": traj[-1:].expand_as(traj)},
         "action": {"next_state": torch.cat([traj[1:], traj[-1:]])},
         "label": label}
        for label, class_trajs in enumerate(trajectories)
        for traj in class_trajs
    ]  # fmt: skip


class WaypointPlans(DataSampler):
    """Hybrid data: a discrete plan of landmarks and the 2D trajectory that executes it.

    A plan visits 1 to `max_len` of the four landmarks (the corners of a square) in order. Its
    tokens are the landmark ids 0..3, then the end token 4 up to length L = max_len + 1. The
    trajectory goes from a random start through the landmarks at constant speed.

    Batch: "x1": b T 2, "tokens": b L (long), "obs": b 2 (the start).
    """

    landmarks = torch.tensor([[-0.8, -0.8], [0.8, -0.8], [0.8, 0.8], [-0.8, 0.8]])
    end_token = 4
    vocab_size = 5

    def __init__(self, num_samples: int = 4096, T: int = 48, max_len: int = 3):
        super().__init__()
        trajectories, plans, starts = [], [], []
        for _ in range(num_samples):
            ids = torch.randperm(4)[: torch.randint(1, max_len + 1, ())]
            start = torch.empty(2).uniform_(-0.3, 0.3)
            points = torch.cat([start[None], self.landmarks[ids]])  # (k + 1) 2
            # Resample the polyline at T points with equal arc length between them.
            arc = torch.cat([torch.zeros(1), (points[1:] - points[:-1]).norm(dim=-1).cumsum(0)])
            s = torch.linspace(0, float(arc[-1]), T)
            seg = (torch.searchsorted(arc, s, right=True) - 1).clamp(max=len(ids) - 1)  # segment of each point
            frac = ((s - arc[seg]) / (arc[seg + 1] - arc[seg]))[:, None]
            trajectories.append(points[seg] + frac * (points[seg + 1] - points[seg]))
            plans.append(torch.cat([ids, torch.full((max_len + 1 - len(ids),), self.end_token)]))
            starts.append(start)
        self._buffer("trajectories", torch.stack(trajectories))  # N T 2
        self._buffer("plans", torch.stack(plans))  # N L
        self._buffer("starts", torch.stack(starts))  # N 2

    def sample(self, num_samples: int) -> dict:
        idx = torch.randint(0, len(self.plans), (num_samples,), device=self.plans.device)
        return {"x1": self.trajectories[idx], "tokens": self.plans[idx], "obs": self.starts[idx]}
