"""Data samplers for the trainers.

`sample(num_samples)` returns a batch dict with "x1" and the optional keys "y", "obs" and "mask"
(see `fm_policies.trainers`). A sampler keeps its data in buffers, so `sampler.to(device)` moves
the data to the GPU and each batch is one index operation.
"""

from abc import ABC, abstractmethod

import torch
import torch.nn as nn


class DataSampler(nn.Module, ABC):
    @abstractmethod
    def sample(self, num_samples: int) -> dict: ...

    @property
    def num_samples(self) -> int | None:
        """Number of different samples that `sample` can return, or None if the data is not a
        finite set (for example a distribution). The trainer uses it to report the epochs."""
        return None

    def _buffer(self, name: str, tensor: torch.Tensor):
        self.register_buffer(name, tensor, persistent=False)


def pad_trajectories(trajectories: list[torch.Tensor], length: int) -> tuple[torch.Tensor, torch.Tensor]:
    """Stacks trajectories (T_i, d) into (N, length, d). Short ones repeat their last state.

    Returns the stack and the true lengths (N,).
    """
    out = torch.stack([torch.cat([traj, traj[-1:].expand(length - len(traj), -1)]) for traj in trajectories])
    return out, torch.tensor([len(traj) for traj in trajectories])


class TrajectorySampler(DataSampler):
    """Full trajectories with a class label. `trajectories[label][i]` is one trajectory (T_i, d).

    Batch: "x1": b T d, "y": b, and with `return_mask` "mask": b T 1 (0 at the padded steps).
    """

    def __init__(self, trajectories: list[list[torch.Tensor]], return_mask: bool = False):
        super().__init__()
        self.num_classes = len(trajectories)
        self.return_mask = return_mask
        flat = [traj for class_trajs in trajectories for traj in class_trajs]
        labels = [label for label, class_trajs in enumerate(trajectories) for _ in class_trajs]
        data, lengths = pad_trajectories(flat, max(len(traj) for traj in flat))
        self._buffer("trajectories", data)  # N T d
        self._buffer("lengths", lengths)  # N
        self._buffer("labels", torch.tensor(labels))  # N

    @property
    def num_samples(self) -> int:
        return len(self.trajectories)

    def sample(self, num_samples: int) -> dict:
        idx = torch.randint(0, len(self.trajectories), (num_samples,), device=self.trajectories.device)
        batch = {"x1": self.trajectories[idx], "y": self.labels[idx]}
        if self.return_mask:
            steps = torch.arange(self.trajectories.shape[1], device=idx.device)
            batch["mask"] = (steps < self.lengths[idx, None]).unsqueeze(-1)  # b T 1
        return batch


class SequenceSampler(DataSampler):
    """Token sequences with a class label. `sequences[label][i]` is one (L,) long tensor.

    Batch: "x1": b L (long), "y": b.
    """

    def __init__(self, sequences: list[list[torch.Tensor]]):
        super().__init__()
        self.num_classes = len(sequences)
        self._buffer("sequences", torch.stack([seq for class_seqs in sequences for seq in class_seqs]).long())
        self._buffer("labels", torch.tensor([label for label, class_seqs in enumerate(sequences) for _ in class_seqs]))

    @property
    def num_samples(self) -> int:
        return len(self.sequences)

    def sample(self, num_samples: int) -> dict:
        idx = torch.randint(0, len(self.sequences), (num_samples,), device=self.sequences.device)
        return {"x1": self.sequences[idx], "y": self.labels[idx]}
