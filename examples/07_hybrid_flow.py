"""Hybrid flow matching: a discrete plan and a continuous trajectory from one model.

The data (`WaypointPlans`) are plans and the trajectories that execute them. A plan is a sequence
of 1 to 3 landmarks A, B, C, D (tokens), and the trajectory visits those landmarks in order.
The model generates both parts together, or one part when the other part is given.

Method: Redondo Garcia, Matoses Gimenez and Alonso-Mora, "Learning Task and Motion Plans from Real
Demonstrations with Hybrid Flow Matching" (2026), https://arxiv.org/abs/2610.04771
Run: uv run examples/07_hybrid_flow.py [--steps 6000]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from fm_policies.data.toy import WaypointPlans
from fm_policies.models import HybridDiT
from fm_policies.paths import MaskedDiscretePath
from fm_policies.simulators import HybridSimulator
from fm_policies.trainers import HybridFlowTrainer

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem
T, L = 48, 4  # steps of a trajectory, tokens of a plan
LANDMARK_NAMES = "ABCD"


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    args = parser.parse_args()

    # 1. Data. A batch has "x1": b T 2 (trajectory), "tokens": b L (plan) and "obs": b 2 (start).
    data = WaypointPlans(T=T, max_len=L - 1).to(DEVICE)

    # 2. Model and training. The trainer adds the loss of the trajectory and the loss of the tokens.
    disc_path = MaskedDiscretePath(mask_index=data.vocab_size)
    model = HybridDiT(T_chunk=T, d_action=2, seq_len=L, vocab_size=data.vocab_size, obs_dim=2).to(DEVICE)
    trainer = HybridFlowTrainer(data, disc_path)
    trainer.train(model, num_steps=args.steps, batch_size=256, lr=4e-4)
    model = trainer.eval_model

    # 3. Sampling. The start state of each part: noise for the trajectory, mask tokens for the plan.
    n = 512
    batch = data.sample(n)  # test cases: start points, and true plans and trajectories
    noise = torch.randn(n, T, 2, device=DEVICE)
    all_masked = torch.full((n, L), disc_path.mask_index, device=DEVICE)
    ts = torch.linspace(0, 1, 51, device=DEVICE)
    simulator = HybridSimulator(model, disc_path)

    # 3a. Both parts together.
    trajectories, plans = simulator.simulate(noise, all_masked, ts, obs=batch["obs"])
    consistent = fraction_that_follows(trajectories, plans, data)
    print(f"Joint samples where the trajectory follows the plan: {consistent:.1%}")

    # 3b. The trajectory for a given plan.
    trajectories_b, _ = simulator.simulate(noise, batch["tokens"], ts, tokens_fixed=True, obs=batch["obs"])
    print(f"Trajectory for a given plan follows it: {fraction_that_follows(trajectories_b, batch['tokens'], data):.1%}")

    # 3c. The plan for a given trajectory.
    _, plans_c = simulator.simulate(batch["x1"], all_masked, ts, x_fixed=True, obs=batch["obs"])
    correct = (plans_c == batch["tokens"]).all(dim=1).float().mean()
    print(f"Plan for a given trajectory is correct: {correct:.1%}")

    plot_samples(trajectories.cpu(), plans.cpu(), data, consistent)


def follows_plan(trajectory: torch.Tensor, plan: torch.Tensor, data: WaypointPlans, tolerance: float = 0.15) -> bool:
    """True if the trajectory (T, 2) passes the landmarks of the plan (L,) in order and stops at the last one."""
    step = 0  # the search for the next landmark starts at this step
    for token in plan:
        if token == data.end_token:
            continue
        distance = (trajectory[step:] - data.landmarks[token]).norm(dim=-1)
        if distance.min() > tolerance:
            return False
        step += int((distance < tolerance).float().argmax())  # first step near the landmark
    stops_there = (trajectory[-1] - trajectory[step]).norm() < tolerance
    return step > 0 and bool(stops_there)


def fraction_that_follows(trajectories: torch.Tensor, plans: torch.Tensor, data: WaypointPlans) -> float:
    results = [follows_plan(trajectory, plan, data) for trajectory, plan in zip(trajectories.cpu(), plans.cpu())]
    return sum(results) / len(results)


def plot_samples(trajectories: torch.Tensor, plans: torch.Tensor, data: WaypointPlans, consistent: float):
    """The first 8 joint samples. The title of each panel is the generated plan."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(2, 4, figsize=(16, 8))
    for ax, trajectory, plan in zip(axes.flat, trajectories, plans):
        ax.plot(*trajectory.T, ".-", markersize=3)
        ax.plot(*trajectory[0], "go")
        for name, point in zip(LANDMARK_NAMES, data.landmarks):
            ax.annotate(name, point, fontsize=16, ha="center", va="center")
        plan_text = " ".join(LANDMARK_NAMES[token] for token in plan if token != data.end_token)
        ax.set(title=f"plan: {plan_text}", xlim=(-1.1, 1.1), ylim=(-1.1, 1.1), aspect="equal")
    fig.suptitle(f"Joint samples of the plan and the trajectory ({consistent:.0%} consistent)")
    fig.tight_layout()
    fig.savefig(OUT_DIR / "samples.jpg", dpi=100)
    print(f"Saved {OUT_DIR / 'samples.jpg'}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
