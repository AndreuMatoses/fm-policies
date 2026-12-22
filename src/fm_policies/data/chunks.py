"""Demonstration data for chunk policies: the transform, the dataset and the HDF5 format.

An episode is a dict of named signals, each a (T, d) array:
    {"obs": {name: (T, d)}, "action": {name: (T, d)}, "label": int}
`action[name][t]` is the command that answers `obs[name][t]`.
"""

import json

import h5py
import numpy as np
import torch
import torch.nn as nn

from fm_policies.data.rotations import quat_conj, quat_mul, quat_rotate, quat_to_6d, sixd_to_quat
from fm_policies.data.samplers import DataSampler, pad_trajectories

ACTION_SCALE_FLOOR = 1e-6  # the smallest scale of an action number


class ChunkTransform(nn.Module):
    """Maps named physical signals to the flat normalized vectors of the model, and back.

    It holds no demonstration data, so a policy can be loaded without the dataset (`to_manifest`
    / `from_manifest`).

    A field is (name, raw dim, kind). The kind sets the processing:
        - "normalize": (x - mean) / std with the dataset statistics
        - "raw":       no change (for example a categorical or binary signal)
        - "quat":      (w, x, y, z) quaternion, converted to `rot_rep` ("6d" or "quat")

    Args:
        - obs_fields, action_fields: ordered lists of (name, dim, kind).
        - stats: {"obs/<name>" or "action/<name>": (mean, std)} for the "normalize" fields.
        - relative: {action field: observation field}. These actions are relative to the pose that
          the observation field has at the start of the chunk (see `to_relative`). Empty = absolute.
        - relative_frame: observation quaternion field. If given, relative positions are in the
          axes of that frame (for example the end effector), else in the axes of the base frame.
        - meta: free JSON-able dict that goes with the policy (control rate, label names, ...).
        - clip_obs: limit of each normalized observation number, in standard deviations (None: no
          limit). A signal that is almost always zero and has rare peaks (the speed of an object
          at a contact) has a small std, so a peak can be 100 std: such an input moves the
          network far from the states of the training.
    """

    def __init__(self, obs_fields: list, action_fields: list, stats: dict, T_chunk: int, n_obs_steps: int = 1,
                 rot_rep: str = "6d", relative: dict | None = None, relative_frame: str | None = None,
                 meta: dict | None = None, clip_obs: float | None = None):  # fmt: skip
        super().__init__()
        assert rot_rep in ("6d", "quat")
        self.fields = {"obs": [tuple(f) for f in obs_fields], "action": [tuple(f) for f in action_fields]}
        self.T_chunk = T_chunk
        self.n_obs_steps = n_obs_steps
        self.rot_rep = rot_rep
        self.relative = relative or {}
        self.relative_frame = relative_frame
        self.meta = meta or {}
        self.clip_obs = clip_obs
        self.register_buffer("_anchor", torch.zeros(()), persistent=False)  # follows `.to(device)`
        self.set_stats(stats)

    def set_stats(self, stats: dict):
        for key, (mean, std) in stats.items():
            self.register_buffer(self._stat(key, "mean"), torch.as_tensor(mean, dtype=torch.float32))
            self.register_buffer(self._stat(key, "std"), torch.as_tensor(std, dtype=torch.float32))

    @staticmethod
    def _stat(key: str, stat: str) -> str:
        return f"{key.replace('/', '_')}_{stat}"

    def _dim(self, dim: int, kind: str) -> int:
        """Dimension of a field in the model vector."""
        return 6 if kind == "quat" and self.rot_rep == "6d" else dim

    @property
    def d_obs(self) -> int:
        """Dimension of one observation frame."""
        return sum(self._dim(dim, kind) for _, dim, kind in self.fields["obs"])

    @property
    def d_action(self) -> int:
        return sum(self._dim(dim, kind) for _, dim, kind in self.fields["action"])

    @property
    def obs_dim(self) -> int:
        """Dimension of the model observation: `n_obs_steps` frames, oldest first."""
        return self.n_obs_steps * self.d_obs

    @property
    def obs_slices(self) -> list:
        """[(name, start, stop), ...] of one observation frame, for `ChunkDiT(obs_mode="xattn")`."""
        slices, start = [], 0
        for name, dim, kind in self.fields["obs"]:
            slices.append((name, start, start + self._dim(dim, kind)))
            start = slices[-1][2]
        return slices

    def model_kwargs(self) -> dict:
        """The arguments of `ChunkDiT` that this transform fixes."""
        return dict(T_chunk=self.T_chunk, d_action=self.d_action, obs_dim=self.obs_dim,
                    obs_slices=self.obs_slices, n_obs_steps=self.n_obs_steps)  # fmt: skip

    ## Physical signals <-> model vectors

    def encode(self, group: str, raw: dict) -> torch.Tensor:
        """Named physical signals {name: ... d_raw} -> one model vector ... d."""
        device = self._anchor.device
        parts = []
        for name, _, kind in self.fields[group]:
            x = torch.as_tensor(raw[name], dtype=torch.float32, device=device)
            if kind == "quat" and self.rot_rep == "6d":
                x = quat_to_6d(x)
            elif kind == "normalize":
                key = f"{group}/{name}"
                x = (x - getattr(self, self._stat(key, "mean"))) / getattr(self, self._stat(key, "std"))
                if group == "obs" and self.clip_obs is not None:
                    x = x.clamp(-self.clip_obs, self.clip_obs)
            parts.append(x)
        return torch.cat(parts, dim=-1)

    def decode(self, group: str, x: torch.Tensor) -> dict:
        """One model vector ... d -> named physical signals {name: ... d_raw}. Inverse of `encode`."""
        out, start = {}, 0
        for name, dim, kind in self.fields[group]:
            part = x[..., start : start + self._dim(dim, kind)]
            start += part.shape[-1]
            if kind == "quat":
                part = sixd_to_quat(part) if self.rot_rep == "6d" else part / part.norm(dim=-1, keepdim=True)
            elif kind == "normalize":
                key = f"{group}/{name}"
                part = part * getattr(self, self._stat(key, "std")) + getattr(self, self._stat(key, "mean"))
            else:
                part = part.clone()  # not a view of x
            out[name] = part
        return out

    def normalize_obs(self, raw_obs: dict) -> torch.Tensor:
        """{name: ... d_raw} -> one observation frame ... d_o. Extra keys are ignored."""
        return self.encode("obs", raw_obs)

    def denormalize_action(self, action: torch.Tensor) -> dict:
        """Model actions ... d_a -> {name: ... d_raw} physical commands (relative, if `relative` is set)."""
        return self.decode("action", action)

    ## Relative actions

    def _relative_pairs(self, action: dict, obs: dict):
        """For each relative action field: its name, its reference, the frame, and if it is a rotation.

        The references have one dimension added if the action has a chunk dimension (b T d and b d).
        """
        kinds = {name: kind for name, _, kind in self.fields["action"]}

        def expand(name, like):
            ref = obs[name]
            return ref.unsqueeze(-2) if like.dim() > ref.dim() else ref

        for name, ref_name in self.relative.items():
            frame = expand(self.relative_frame, action[name]) if self.relative_frame else None
            yield name, expand(ref_name, action[name]), frame, kinds[name] == "quat"

    def to_relative(self, action: dict, obs: dict) -> dict:
        """Absolute physical actions -> actions relative to the reference pose in `obs`.

        A rotation becomes ref^-1 * q (the rotation as seen from the reference). A position becomes
        p - ref, turned into the axes of `relative_frame` if it is set. `obs` is the raw observation
        at the start of the chunk. Fields that are not in `relative` do not change.
        """
        out = dict(action)
        for name, ref, frame, is_rotation in self._relative_pairs(action, obs):
            if is_rotation:
                out[name] = quat_mul(quat_conj(ref), action[name])
            else:
                delta = action[name] - ref
                out[name] = delta if frame is None else quat_rotate(quat_conj(frame), delta)
        return out

    def to_absolute(self, action: dict, obs: dict) -> dict:
        """Inverse of `to_relative`."""
        out = dict(action)
        for name, ref, frame, is_rotation in self._relative_pairs(action, obs):
            if is_rotation:
                out[name] = quat_mul(ref, action[name])
            else:
                out[name] = ref + (action[name] if frame is None else quat_rotate(frame, action[name]))
        return out

    def reference(self, raw_obs: dict, batch_size: int) -> dict:
        """The observation fields that the relative actions need, as tensors {name: B d}."""
        names = {*self.relative.values(), *([self.relative_frame] if self.relative_frame else [])}
        device = self._anchor.device
        # The copy keeps the reference fixed if the caller changes its observation tensors in place.
        return {n: torch.as_tensor(raw_obs[n], dtype=torch.float32, device=device).reshape(batch_size, -1).clone()
                for n in names}  # fmt: skip

    def rebase(self, chunk: torch.Tensor, old_obs: dict, new_obs: dict) -> torch.Tensor:
        """A model chunk that is relative to `old_obs` -> the same motion relative to `new_obs`."""
        absolute = self.to_absolute(self.decode("action", chunk), old_obs)
        return self.encode("action", self.to_relative(absolute, new_obs))

    ## Save and load

    def to_manifest(self) -> dict:
        """JSON-able dict with all that `from_manifest` needs."""
        stats = {}
        for group, fields in self.fields.items():
            for name, _, kind in fields:
                if kind == "normalize":
                    key = f"{group}/{name}"
                    stats[key] = [getattr(self, self._stat(key, s)).tolist() for s in ("mean", "std")]
        clip = {} if self.clip_obs is None else {"clip_obs": self.clip_obs}
        return {"obs_fields": self.fields["obs"], "action_fields": self.fields["action"], "stats": stats,
                "T_chunk": self.T_chunk, "n_obs_steps": self.n_obs_steps, "rot_rep": self.rot_rep,
                "relative": self.relative, "relative_frame": self.relative_frame, "meta": self.meta, **clip}  # fmt: skip

    @classmethod
    def from_manifest(cls, manifest: dict) -> "ChunkTransform":
        return cls(**manifest)


def _label(episode: dict) -> int | list[int]:
    """The label of an episode: one number, or a list with one number for each attribute."""
    label = np.asarray(episode.get("label", 0))
    return int(label) if label.ndim == 0 else [int(k) for k in label]


class ChunkDataset(DataSampler):
    """Action chunks with observation history, sampled from demonstration episodes.

    A sample starts at a random step t of an episode:
        "x1":  b T_chunk d_a   actions [a_t, ..., a_{t+T_chunk-1}], normalized
        "obs": b (n_obs_steps * d_o)   frames [o_{t-n+1}, ..., o_t], normalized
        "y":   b               the episode label (b Q if the label of an episode is a list of Q
                               labels, one for each attribute: see `fm_policies.models`)
    Steps before the start repeat the first frame. Steps after the end repeat the last action, so
    the policy learns to hold the last command.

    An episode can have "weight": a number, its relative probability in the sampling (default 1).
    Use it for data that is not balanced, for example many episodes of one behavior and few of
    another one.

    An episode can have "valid_until": (T,) integers. A chunk that starts at step t then counts
    in the loss only before step valid_until[t] (the batch gets a "mask"). Use it for an episode
    with an event that the observation at step t cannot show, for example a push at a later
    step: the actions after the push react to it, and a chunk from before must not learn them.

    Args:
        - episodes: list of episode dicts (see the module docstring), or use `from_h5`.
        - obs_fields, action_fields: names of the signals to use (default: all, in episode order).
        - raw_fields: names of the fields to keep without normalization.
        - normalize: False keeps all fields raw. Fields with a name that ends in "quat" are
          always treated as quaternions.
        - relative_actions: {action field: observation field}. The model then learns these actions
          relative to the observed pose at the start of each chunk, for example
          {"tcp_target_pos": "tcp_pos", "tcp_target_quat": "tcp_quat"}. Default: absolute actions.
        - relative_frame: observation quaternion field (for example "tcp_quat"). Relative positions
          are then in the axes of that frame.
        - val_fraction: part of the episodes held out for `sample_val`.
        - meta: free dict stored in the transform (control rate, label names, ...).
        - clip_obs: see `ChunkTransform`.
        - action_norm: "std" (mean 0, std 1); "range": the smallest and the largest value of the
          data become -1 and 1, as in Diffusion Policy; or "capped": as "std", but the scale is
          large enough that no value is more than 5 from 0. An action that is almost always zero
          has a small std. With "std" its rare large values (70 std in one data set) are then far
          outside of the noise that the flow starts from, and the model does not learn them well.
    """

    def __init__(self, episodes: list[dict], T_chunk: int, obs_fields: list[str] | None = None,
                 action_fields: list[str] | None = None, n_obs_steps: int = 1, rot_rep: str = "6d",
                 normalize: bool = True, raw_fields: tuple = (), relative_actions: dict | None = None,
                 relative_frame: str | None = None, val_fraction: float = 0.0, seed: int = 0,
                 return_mask: bool = False, meta: dict | None = None, clip_obs: float | None = None,
                 action_norm: str = "std"):  # fmt: skip
        super().__init__()
        assert action_norm in ("std", "range", "capped")
        self.T_chunk, self.n_obs_steps, self.return_mask = T_chunk, n_obs_steps, return_mask
        labels = np.array([_label(ep) for ep in episodes])  # N, or N Q for attributes
        self.num_classes = int(labels.max()) + 1 if labels.ndim == 1 else tuple(int(k) + 1 for k in labels.max(0))
        self.has_limit = any(ep.get("valid_until") is not None for ep in episodes)
        self.has_weights = any(ep.get("weight") is not None for ep in episodes)

        order = np.random.default_rng(seed).permutation(len(episodes))
        n_val = round(val_fraction * len(episodes))
        splits = {"val": [episodes[i] for i in order[:n_val]], "train": [episodes[i] for i in order[n_val:]]}

        def kind(name):
            if name.endswith("quat"):
                return "quat"
            return "normalize" if normalize and name not in raw_fields else "raw"

        names = {"obs": obs_fields or list(episodes[0]["obs"]), "action": action_fields or list(episodes[0]["action"])}
        fields = {g: [(n, int(np.shape(episodes[0][g][n])[-1]), kind(n)) for n in names[g]] for g in names}
        self.transform = ChunkTransform(fields["obs"], fields["action"], {}, T_chunk, n_obs_steps, rot_rep,
                                        relative_actions, relative_frame, meta, clip_obs)  # fmt: skip

        # The buffers hold the physical values. A batch is converted when it is sampled, because a
        # relative action depends on the start of its chunk.
        def stack(episode, group):
            return torch.cat([torch.as_tensor(episode[group][n], dtype=torch.float32) for n in names[group]], dim=-1)

        for split, eps in splits.items():
            if not eps:
                continue
            length = max(len(ep["action"][names["action"][0]]) for ep in eps) + T_chunk
            obs, lengths = pad_trajectories([stack(ep, "obs") for ep in eps], length)
            actions, _ = pad_trajectories([stack(ep, "action") for ep in eps], length)
            self._buffer(f"{split}_obs", obs)  # N T_pad d_o_raw
            self._buffer(f"{split}_actions", actions)  # N T_pad d_a_raw
            self._buffer(f"{split}_lengths", lengths)  # N
            self._buffer(f"{split}_labels", torch.tensor([_label(ep) for ep in eps]))  # N, or N Q
            if self.has_weights:
                self._buffer(f"{split}_weights", torch.tensor([float(ep.get("weight", 1.0)) for ep in eps]))  # N
            if self.has_limit:  # N T_pad: where a chunk from each step stops to count
                limit = torch.full(actions.shape[:2], 2**30, dtype=torch.long)
                for row, ep in enumerate(eps):
                    if ep.get("valid_until") is not None:
                        values = torch.as_tensor(np.asarray(ep["valid_until"]), dtype=torch.long)
                        limit[row, : len(values)] = values
                self._buffer(f"{split}_valid", limit)

        # Normalization statistics from the training episodes. The statistics of a relative action
        # come from sampled chunks. An observation that is constant in the data is only centered:
        # a division by its very small std would make sensor noise very large. An action is the
        # opposite case. The model output has a small error in normalized units, and the scale
        # turns it into a physical command. With scale 1, an action that is always 0 in the data
        # (a base that never turns) got commands of 0.08 for each step, and the robot drove
        # away. So an action keeps its real std, with a floor that only prevents a division by 0.
        relative_chunks = {}
        if relative_actions:
            chunks = self._indices("train", 4096, torch.Generator().manual_seed(seed))
            relative_chunks = {name: self._physical("train", *chunks)[1][name] for name in relative_actions}
        stats = {}
        for group in names:
            for name, _, field_kind in fields[group]:
                if field_kind == "normalize":
                    values = relative_chunks.get(name) if group == "action" else None
                    if values is None:
                        values = torch.cat([torch.as_tensor(ep[group][name]) for ep in splits["train"]])
                    values = values.reshape(-1, values.shape[-1]).float()
                    center, scale = values.mean(dim=0), values.std(dim=0)
                    if group == "action" and action_norm == "range":
                        low, high = values.amin(dim=0), values.amax(dim=0)
                        center, scale = (low + high) / 2, (high - low) / 2
                    if group == "action" and action_norm == "capped":
                        scale = torch.maximum(scale, (values - center).abs().amax(dim=0) / 5)
                    if group == "obs":  # an input that is constant in the data is only centered
                        scale = torch.where(scale < 1e-4, torch.ones_like(scale), scale)
                    else:  # an output keeps its real scale, see the comment above
                        scale = scale.clamp(min=ACTION_SCALE_FLOOR)
                    stats[f"{group}/{name}"] = (center, scale)
        self.transform.set_stats(stats)

    @property
    def num_samples(self) -> int:
        """Number of different training chunks: one for each step of each training episode."""
        return int(self.train_lengths.sum())

    @classmethod
    def from_h5(cls, path: str, T_chunk: int, **kwargs) -> "ChunkDataset":
        """Builds the dataset from a file that `save_episodes` wrote. The file meta goes to `meta`."""
        episodes, meta = load_episodes(path)
        return cls(episodes, T_chunk, meta={**meta, **kwargs.pop("meta", {})}, **kwargs)

    def _split(self, group: str, x: torch.Tensor) -> dict:
        """Buffer vector ... d_raw -> {name: ... dim}."""
        out, start = {}, 0
        for name, dim, _ in self.transform.fields[group]:
            out[name], start = x[..., start : start + dim], start + dim
        return out

    def _indices(self, split: str, num_samples: int, generator: torch.Generator | None = None):
        """Random chunks: the episode (b,), the start step (b,) and the episode length (b,)."""
        lengths = getattr(self, f"{split}_lengths")
        if self.has_weights:  # an episode with a larger weight comes more often
            idx = torch.multinomial(
                getattr(self, f"{split}_weights"), num_samples, replacement=True, generator=generator
            )
        else:
            idx = torch.randint(0, len(lengths), (num_samples,), device=lengths.device, generator=generator)
        start = torch.rand(num_samples, device=lengths.device, generator=generator) * lengths[idx]
        return idx, start.long(), lengths[idx]  # the start is in [0, length - 1]

    def _physical(self, split: str, idx: torch.Tensor, start: torch.Tensor, lengths: torch.Tensor):
        """Physical observation frames {name: b n d} and action chunks {name: b T_chunk d} of the chunks."""
        device = idx.device
        steps = start[:, None] + torch.arange(self.T_chunk, device=device)  # b T_chunk
        history = (start[:, None] - torch.arange(self.n_obs_steps - 1, -1, -1, device=device)).clamp(min=0)  # b n
        obs = self._split("obs", getattr(self, f"{split}_obs")[idx[:, None], history])
        action = self._split("action", getattr(self, f"{split}_actions")[idx[:, None], steps])
        if self.transform.relative:
            action = self.transform.to_relative(action, {name: frames[:, -1] for name, frames in obs.items()})
        return obs, action

    def _sample(self, split: str, num_samples: int) -> dict:
        idx, start, lengths = self._indices(split, num_samples)
        obs, action = self._physical(split, idx, start, lengths)
        batch = {
            "x1": self.transform.encode("action", action),  # b T_chunk d_a
            "obs": self.transform.encode("obs", obs).flatten(1),  # b (n d_o)
            "y": getattr(self, f"{split}_labels")[idx],
        }
        if self.return_mask or self.has_limit:
            steps = start[:, None] + torch.arange(self.T_chunk, device=idx.device)  # b T_chunk
            mask = torch.ones_like(steps, dtype=torch.bool)
            if self.return_mask:
                mask &= steps < lengths[:, None]
            if self.has_limit:
                mask &= steps < getattr(self, f"{split}_valid")[idx, start][:, None]
            batch["mask"] = mask.unsqueeze(-1)  # b T_chunk 1
        return batch

    def sample(self, num_samples: int) -> dict:
        return self._sample("train", num_samples)

    def sample_val(self, num_samples: int) -> dict | None:
        """A batch of the held-out episodes, or None if `val_fraction` is 0."""
        return self._sample("val", num_samples) if hasattr(self, "val_obs") else None


## HDF5 format: one group per episode, `episode_000000/{obs,action}/<name>` datasets (T, d), a `label`
## attribute per episode, and a JSON `meta` attribute on the file.


def save_episodes(path: str, episodes: list[dict], meta: dict | None = None):
    with h5py.File(path, "w") as f:
        f.attrs["meta"] = json.dumps(meta or {})
        for i, episode in enumerate(episodes):
            group = f.create_group(f"episode_{i:06d}")
            group.attrs["label"] = _label(episode)
            for kind in ("obs", "action"):
                for name, values in episode[kind].items():
                    group.create_dataset(f"{kind}/{name}", data=np.asarray(values, dtype=np.float32))


def load_episodes(path: str) -> tuple[list[dict], dict]:
    """Returns the episodes and the file meta."""
    with h5py.File(path, "r") as f:
        episodes = [
            {"obs": {name: data[:] for name, data in f[key]["obs"].items()},
             "action": {name: data[:] for name, data in f[key]["action"].items()},
             "label": _label({"label": f[key].attrs.get("label", 0)})}
            for key in sorted(f.keys())
        ]  # fmt: skip
        return episodes, json.loads(f.attrs.get("meta", "{}"))
