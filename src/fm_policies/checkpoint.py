"""Load the checkpoints that `Trainer.save_checkpoint` writes (`step_XXXXXX.pt` in a run folder).

A policy also needs its architecture and its transform. `save_policy_config` writes both to
`policy.json` in the run folder, so `load_policy` needs no dataset.
"""

import glob
import json
import os

import torch
import torch.nn as nn

from fm_policies.data.chunks import ChunkTransform
from fm_policies.models import ChunkDiT


def find_checkpoint(path: str, step: int | None = None) -> str:
    """Resolves a checkpoint file from a file path or a run folder (the last step by default)."""
    if os.path.isfile(path):
        return path
    if step is not None:
        return os.path.join(path, f"step_{step:06d}.pt")
    checkpoints = sorted(glob.glob(os.path.join(path, "step_*.pt")))
    if not checkpoints:
        raise FileNotFoundError(f"no step_*.pt checkpoint in {path}")
    return checkpoints[-1]


def load_weights(model: nn.Module, path: str, step: int | None = None, ema: bool = True) -> nn.Module:
    """Loads weights into `model` and sets it to eval mode.

    A checkpoint has the EMA weights, the raw weights, or both (`Trainer.train(save_raw=True)`).
    `ema=True` takes the EMA weights if the file has them. `ema=False` takes the raw weights.
    """
    checkpoint = torch.load(find_checkpoint(path, step), map_location="cpu")
    weights = checkpoint["ema"] if ema and checkpoint["ema"] is not None else checkpoint["model"]
    assert weights is not None, "the checkpoint has no raw weights: train with save_raw=True, or load with ema=True"
    model.load_state_dict(weights)
    return model.eval()


def load_config(run_dir: str) -> dict:
    """Reads the `config.json` of a run folder."""
    with open(os.path.join(run_dir, "config.json")) as f:
        return json.load(f)


def save_policy_config(run_dir: str, model_kwargs: dict, transform: ChunkTransform):
    """Writes the `ChunkDiT` arguments and the transform manifest to `policy.json`."""
    with open(os.path.join(run_dir, "policy.json"), "w") as f:
        json.dump({"model": model_kwargs, "transform": transform.to_manifest()}, f, indent=2)


def load_policy(run_dir: str, device="cpu", step: int | None = None, ema: bool = True):
    """Builds the model and the transform of a run and loads the weights. Returns (net, transform)."""
    with open(os.path.join(run_dir, "policy.json")) as f:
        config = json.load(f)
    transform = ChunkTransform.from_manifest(config["transform"]).to(device)
    net = load_weights(ChunkDiT(**config["model"]), run_dir, step, ema).to(device)
    return net, transform
