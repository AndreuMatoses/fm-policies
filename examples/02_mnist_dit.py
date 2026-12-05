"""Image generation with a DiT on MNIST, with classifier-free guidance.

Run: uv run examples/02_mnist_dit.py [--steps 3000]    (needs the `examples` extra)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch
from torchvision.utils import make_grid

from fm_policies.data.mnist import MNIST
from fm_policies.models import DiTVectorField
from fm_policies.simulators import EulerSimulator, VectorFieldODE
from fm_policies.trainers import FlowTrainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=3000)
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    # 1. Data and model: 1 x 32 x 32 images, the digit is the label.
    data = MNIST().to(DEVICE)
    model = DiTVectorField(img_size=32, patch_size=4, dim=256, depth=8, heads=8, num_classes=10).to(DEVICE)

    # 2. Training.
    trainer = FlowTrainer(data, p_uncond=0.35, use_autocast=True)
    losses = trainer.train(model, num_steps=args.steps, batch_size=256, lr=4e-4, use_wandb=args.wandb)
    model = trainer.eval_model

    # 3. Sampling: 10 images of each digit, for three guidance scales.
    y = torch.arange(10, device=DEVICE).repeat_interleave(10)  # 100
    ts = torch.linspace(0, 1, 101, device=DEVICE)
    samples = {}
    for guidance_scale in (1.0, 3.0, 5.0):
        x0 = torch.randn(len(y), 1, 32, 32, device=DEVICE)
        simulator = EulerSimulator(VectorFieldODE(model, guidance_scale))
        samples[guidance_scale] = simulator.simulate(x0, ts, y=y)  # 100 1 32 32
    plot_samples(samples, losses)


def plot_samples(samples: dict, losses: list):
    """One grid for each guidance scale, with one row for each digit."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(samples), figsize=(8 * len(samples), 8))
    for ax, (guidance_scale, images) in zip(axes, samples.items()):
        ax.imshow(make_grid(images, nrow=10, normalize=True).permute(1, 2, 0).cpu())
        ax.set_title(f"Guidance scale {guidance_scale}", fontsize=20)
        ax.axis("off")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.jpg", dpi=80)

    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set(xlabel="step", ylabel="loss", yscale="log")
    fig.savefig(OUT_DIR / "loss.jpg", dpi=100)
    print(f"Saved the plots to {OUT_DIR}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
