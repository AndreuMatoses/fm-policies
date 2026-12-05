"""Flow matching on a 2D Gaussian mixture, with classifier-free guidance.

The smallest complete example: data sampler -> model -> trainer -> simulator.
Run: uv run examples/01_gmm_2d.py        (less than one minute on a CPU)
"""

import math
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from fm_policies.data.toy import GMM
from fm_policies.models import MLPVectorField
from fm_policies.paths import LinearPath
from fm_policies.simulators import EulerMaruyamaSimulator, EulerSimulator, LangevinFlowSDE, VectorFieldODE
from fm_policies.trainers import FlowTrainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem


def main():
    # 1. Data: three modes on a circle. The label y is the index of the mode.
    angles = torch.tensor([0.0, 2 * math.pi / 3, 4 * math.pi / 3])
    means = 2 * torch.stack([torch.cos(angles), torch.sin(angles)], dim=1)  # 3 2
    data = GMM(means, stds=torch.full((3,), 0.2)).to(DEVICE)

    # 2. Model and training.
    # p_uncond > 0 replaces the label by the null label for a part of each batch. The model then
    # also learns the field without a label, which guidance needs at sampling time.
    path = LinearPath()
    model = MLPVectorField(dim=2, hidden_dim=256, num_classes=3).to(DEVICE)
    trainer = FlowTrainer(data, path, p_uncond=0.25)
    losses = trainer.train(model, num_steps=3000, batch_size=256, lr=1e-3)
    model = trainer.eval_model  # the EMA weights

    # 3. Sampling: integrate from noise x0 (t=0) to data (t=1), here with 50 steps.
    n = 250  # samples for each label
    y = torch.arange(3, device=DEVICE).repeat_interleave(n)  # 3n
    x0 = torch.randn(3 * n, 2, device=DEVICE)
    ts = torch.linspace(0, 1, 51, device=DEVICE)

    guided = VectorFieldODE(model, guidance_scale=2.0)
    x_guided = EulerSimulator(guided).simulate(x0, ts, y=y)
    x_no_label = EulerSimulator(VectorFieldODE(model)).simulate(x0, ts)
    x_sde = EulerMaruyamaSimulator(LangevinFlowSDE(guided, path, sigma=1.0)).simulate(x0, ts, y=y)

    target = data.sample(3 * n)
    panels = {  # title -> (points, label of each point)
        "Data": (target["x1"], target["y"]),
        "ODE, guidance 2": (x_guided, y),
        "ODE, no label": (x_no_label, torch.zeros_like(y)),
        "SDE, guidance 2, sigma 1": (x_sde, y),
    }
    plot_samples(losses, panels)


def plot_samples(losses: list, panels: dict):
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, len(panels) + 1, figsize=(5 * len(panels) + 5, 5))
    axes[0].plot(losses)
    axes[0].set(title="Training loss", xlabel="step", yscale="log")
    for ax, (title, (x, labels)) in zip(axes[1:], panels.items()):
        ax.scatter(*x.cpu().T, c=labels.cpu(), cmap="brg", vmin=0, vmax=2, s=4)
        ax.set(title=title, xlim=(-4, 4), ylim=(-4, 4), aspect="equal")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.jpg", dpi=120)
    print(f"Saved {OUT_DIR / 'samples.jpg'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
