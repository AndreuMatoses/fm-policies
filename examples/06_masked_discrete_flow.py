"""Masked discrete flow matching on token sequences.

The data are curves of three shapes. Each curve becomes a sequence of L tokens: the value at each
position, cut into S bins. The model starts from all-mask tokens and reveals them.

The plot compares the sampler options. Each curve of the data has a random height, so a good
sample is one clean curve at any height.
Run: uv run examples/06_masked_discrete_flow.py [--steps 6000] [--animate]
"""

import argparse
import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from fm_policies.data.samplers import SequenceSampler
from fm_policies.models import DiscreteDiT
from fm_policies.paths import MaskedDiscretePath
from fm_policies.simulators import MaskedDiscreteSimulator
from fm_policies.trainers import MaskedDiscreteFlowTrainer
from fm_policies.viz.animation import animate_unmasking

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem
SHAPES = ["sin", "square", "cycloid"]
L, S = 80, 64  # sequence length, vocabulary size (the mask token has the index S)
Y_MIN, Y_MAX = -8.0, 8.0  # range of the values that the S bins cover


def to_tokens(values: torch.Tensor) -> torch.Tensor:
    """Values in [Y_MIN, Y_MAX] -> bin index 0..S-1."""
    return ((values - Y_MIN) / (Y_MAX - Y_MIN) * S).floor().clamp(0, S - 1).long()


def to_values(tokens: torch.Tensor) -> torch.Tensor:
    """Bin index -> the value at the center of the bin."""
    return Y_MIN + (tokens + 0.5) * (Y_MAX - Y_MIN) / S


def make_curve(shape: str) -> torch.Tensor:
    """One curve (L,) of the given shape, at a random height."""
    s = torch.linspace(0, 1, L)
    if shape == "sin":
        curve = torch.sin(6 * math.pi * s)
    elif shape == "square":
        curve = torch.sign(torch.sin(6 * math.pi * s))
    else:
        curve = 1 - torch.cos(20 * math.pi * s)
    return curve + torch.empty(1).uniform_(-5, 5)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--animate", action="store_true", help="also save a video of the reveal process")
    args = parser.parse_args()

    # 1. Data: 256 token sequences for each shape. The label is the shape.
    sequences = []  # sequences[label] = list of (L,) long tensors
    for shape in SHAPES:
        sequences.append([to_tokens(make_curve(shape)) for _ in range(256)])
    data = SequenceSampler(sequences).to(DEVICE)

    # 2. Model and training. The model predicts the clean token at each masked position.
    path = MaskedDiscretePath(mask_index=S)
    model = DiscreteDiT(seq_len=L, vocab_size=S, dim=256, depth=4, heads=8, num_classes=len(SHAPES)).to(DEVICE)
    trainer = MaskedDiscreteFlowTrainer(data, path, p_uncond=0.35)
    trainer.train(model, num_steps=args.steps, batch_size=256, lr=4e-4)
    model = trainer.eval_model

    # 3. Sampling: 5 sequences for each shape, with four sampler settings.
    y = torch.arange(len(SHAPES), device=DEVICE).repeat_interleave(5)  # 15
    all_masked = torch.full((len(y), L), path.mask_index, device=DEVICE)

    def sample(num_steps: int, **options) -> torch.Tensor:
        simulator = MaskedDiscreteSimulator(model, path, **options)
        return simulator.simulate(all_masked, torch.linspace(0, 1, num_steps + 1, device=DEVICE), y=y)  # 15 L

    samples = {
        "random order, 100 steps": sample(100),
        "random order, 1000 steps": sample(1000),
        "confidence order, 100 steps": sample(100, order="confidence"),
        "argmax, confidence order, 100 steps": sample(100, order="confidence", token_choice="argmax"),
    }
    plot_samples(samples, y.cpu())

    if args.animate:  # one sequence for each shape
        one_each = slice(0, None, 5)
        ts = torch.linspace(0, 1, 401, device=DEVICE)
        simulator = MaskedDiscreteSimulator(model, path)
        tokens = simulator.simulate(all_masked[one_each], ts, y=y[one_each], return_trajectory=True)  # 3 401 L
        animate_unmasking(tokens, S, OUT_DIR / "unmasking.mp4", decode=to_values, labels=y[one_each], every=5)


def plot_samples(samples: dict, y: torch.Tensor):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(samples), figsize=(6 * len(samples), 5))
    for ax, (title, tokens) in zip(axes, samples.items()):
        for curve, label in zip(to_values(tokens).cpu(), y):
            ax.plot(curve, color=f"C{label}", alpha=0.6, linewidth=1)
        ax.set(title=title, ylim=(Y_MIN, Y_MAX), xlabel="position")
    fig.legend(handles=[plt.Line2D([], [], color=f"C{i}", label=shape) for i, shape in enumerate(SHAPES)])
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.jpg", dpi=100)
    print(f"Saved {OUT_DIR / 'samples.jpg'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
