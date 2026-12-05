"""A chunk policy for a 2D point robot, in closed loop.

The main example for policies. It has four parts:
    1. demonstrations -> ChunkDataset
    2. ChunkDiT + FlowTrainer -> a saved policy
    3. the control loop of one robot
    4. a comparison of the three policy classes

The robot moves from a start to a goal along one of three motion styles (the class label). The
observation is the state and the goal. The action is the next state.
Run: uv run examples/05_chunked_policy_2d.py [--steps 6000] [--animate] [--wandb]
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import torch

from fm_policies.checkpoint import load_policy, save_policy_config
from fm_policies.data.chunks import ChunkDataset
from fm_policies.data.toy import make_trajectories, point_robot_episodes
from fm_policies.models import ChunkDiT
from fm_policies.policies import EnsemblePolicy, RecedingPolicy, RTCPolicy, soft_mask
from fm_policies.trainers import FlowTrainer
from fm_policies.viz.animation import animate_policy

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem
STYLES = ["sin", "square", "spiral"]
T_CHUNK = 30  # actions that the model generates at one time
N_ACTION_EXEC = 4  # actions that the robot executes before the policy plans again


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--steps", type=int, default=6000)
    parser.add_argument("--animate", action="store_true", help="also save a video of each policy")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    # 1. Demonstrations: 256 episodes of 80 steps for each style.
    # An episode is {"obs": {"state", "goal"}, "action": {"next_state"}, "label": style index}.
    episodes = point_robot_episodes([make_trajectories(style, 256, 80) for style in STYLES])
    data = ChunkDataset(episodes, T_CHUNK, val_fraction=0.05).to(DEVICE)
    transform = data.transform  # normalization and layout of the observation and action vectors

    # 2. Model and training. `save_policy_config` stores the model arguments and the transform,
    # so that the run folder is sufficient to load the policy.
    model_kwargs = dict(**transform.model_kwargs(), num_classes=data.num_classes, dim=256, depth=4, heads=8)
    model = ChunkDiT(**model_kwargs).to(DEVICE)
    trainer = FlowTrainer(data, p_uncond=0.2)
    losses = trainer.train(model, num_steps=args.steps, batch_size=256, lr=4e-4, use_wandb=args.wandb)
    save_policy_config(trainer.output_dir, model_kwargs, transform)

    # 3. The control loop of one robot. `y=0` selects the first style.
    net, transform = load_policy(trainer.output_dir, DEVICE)
    policy = RecedingPolicy(net, transform, n_action_exec=N_ACTION_EXEC, y=0)
    policy.reset()
    state, goal = torch.tensor([-8.0, 8.0]), torch.tensor([8.0, -8.0])
    for _ in range(100):
        action = policy.step({"state": state, "goal": goal})  # physical values in, physical values out
        state = action["next_state"][0]  # the point robot goes to the commanded state
    print(f"One robot: distance to the goal after 100 steps = {(state.cpu() - goal).norm():.2f}")

    # 4. The three policy classes, each with one environment for each style (batch size 3).
    common = dict(batch_size=len(STYLES), y=torch.arange(len(STYLES)), num_steps=20)
    policies = {
        "Receding": RecedingPolicy(net, transform, n_action_exec=N_ACTION_EXEC, **common),
        "RTC": RTCPolicy(net, transform, n_action_exec=N_ACTION_EXEC, inference_delay=1, **common),
        "Ensemble": EnsemblePolicy(net, transform, **common),
    }
    start = torch.tensor([-8.0, 8.0], device=DEVICE).expand(len(STYLES), 2)
    goal = torch.tensor([8.0, -8.0], device=DEVICE).expand(len(STYLES), 2)
    rollouts = {name: rollout(policy, start, goal) for name, policy in policies.items()}

    plot_rollouts(rollouts, goal[0].cpu(), losses)
    if args.animate:
        rtc_weight = soft_mask(T_CHUNK, N_ACTION_EXEC, inference_delay=1)
        for name, (states, plans) in rollouts.items():
            weight = rtc_weight if name == "RTC" else None
            animate_policy(states[0], plans, OUT_DIR / f"{name.lower()}.mp4", goal[0], weight, title=name)


def rollout(policy, start: torch.Tensor, goal: torch.Tensor, num_steps: int = 100):
    """Runs the policy in closed loop. Returns the states (B, num_steps + 1, 2) and, for the first
    environment, the plan of the policy at each step (a list of T_chunk 2 tensors)."""
    policy.reset()
    states, plans = [start], []
    for _ in range(num_steps):
        action = policy.step({"state": states[-1], "goal": goal})
        states.append(action["next_state"])
        plans.append(policy.plan()["next_state"][0])
    return torch.stack(states, dim=1).cpu(), plans


def plot_rollouts(rollouts: dict, goal: torch.Tensor, losses: list):
    """Rows: policy classes. Columns: styles. The title has the mean acceleration (small = smooth)."""
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(len(rollouts), len(STYLES), figsize=(5 * len(STYLES), 5 * len(rollouts)))
    for row, (name, (states, _)) in enumerate(rollouts.items()):
        acceleration = states.diff(n=2, dim=1).norm(dim=-1).mean(dim=1)  # B
        for col, style in enumerate(STYLES):
            ax = axes[row, col]
            ax.plot(*states[col].T, ".-", markersize=3, linewidth=1)
            ax.plot(*states[col, 0], "go", markersize=12)
            ax.plot(*goal, "r*", markersize=12)
            ax.set(title=f"{name}, {style} (mean accel. {acceleration[col]:.3f})", aspect="equal")
            ax.set(xlim=(-11, 11), ylim=(-11, 11))
    fig.tight_layout()
    fig.savefig(OUT_DIR / "closed_loop.jpg", dpi=100)

    fig, ax = plt.subplots()
    ax.plot(losses)
    ax.set(xlabel="step", ylabel="loss", yscale="log")
    fig.savefig(OUT_DIR / "loss.jpg", dpi=100)
    print(f"Saved the plots to {OUT_DIR}")


if __name__ == "__main__":
    plt.switch_backend("Agg")  # the example only saves files
    main()
