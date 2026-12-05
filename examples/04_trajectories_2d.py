"""Full-horizon generation of 2D trajectories, with a motion style as the class label.

The model is the same ChunkDiT as for policies. Here the "chunk" is the full trajectory and there
is no observation.
Run: uv run examples/04_trajectories_2d.py [--steps 6000] [--animate]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from fm_policies.data.samplers import TrajectorySampler
from fm_policies.data.toy import make_trajectories
from fm_policies.models import ChunkDiT
from fm_policies.simulators import EulerSimulator, VectorFieldODE
from fm_policies.trainers import FlowTrainer
from fm_policies.viz.animation import animate_flow

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem
STYLES = ["sin", "square", "spiral"]
T = 80  # steps of a trajectory


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--animate", action="store_true", help="also save a video of the flow")
    args = parser.parse_args()

    # 1. Data: 512 trajectories for each style, between random points of [-10, 10]^2.
    # The division by 10 scales the data to [-1, 1], which matches the scale of the noise.
    trajectories = []  # trajectories[label] = list of (T, 2) tensors
    for style in STYLES:
        trajectories.append([trajectory / 10 for trajectory in make_trajectories(style, 512, T)])
    data = TrajectorySampler(trajectories).to(DEVICE)

    # 2. Model and training.
    model = ChunkDiT(T_chunk=T, d_action=2, dim=256, depth=4, heads=8, num_classes=len(STYLES)).to(DEVICE)
    trainer = FlowTrainer(data, p_uncond=0.2)
    trainer.train(model, num_steps=args.steps, batch_size=256, lr=4e-4)
    model = trainer.eval_model

    # 3. Sampling: 6 trajectories for each style. `return_trajectory` keeps all states of the flow.
    y = torch.arange(len(STYLES), device=DEVICE).repeat_interleave(6)  # 18
    x0 = torch.randn(len(y), T, 2, device=DEVICE)
    ts = torch.linspace(0, 1, 51, device=DEVICE)
    simulator = EulerSimulator(VectorFieldODE(model, guidance_scale=2.0))
    xs = simulator.simulate(x0, ts, y=y, return_trajectory=True).cpu()  # 18 51 T 2

    plot_flow(xs, y.cpu(), ts.cpu())
    if args.animate:
        animate_flow(xs, OUT_DIR / "flow.mp4", labels=y, every=2)


def plot_flow(xs: torch.Tensor, y: torch.Tensor, ts: torch.Tensor, shown: tuple = (0, 25, 40, 50)):
    """Rows: one style each. Columns: the state at four times between noise (t=0) and data (t=1)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(STYLES), len(shown), figsize=(4 * len(shown), 4 * len(STYLES)))
    for row, style in enumerate(STYLES):
        for col, i in enumerate(shown):
            for trajectory in xs[y == row, i]:  # T 2
                axes[row, col].plot(*trajectory.T, linewidth=1)
            axes[row, col].set(title=f"{style}, t = {ts[i]:.2f}", xlim=(-1.5, 1.5), ylim=(-1.5, 1.5), aspect="equal")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.jpg", dpi=100)
    print(f"Saved {OUT_DIR / 'samples.jpg'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
