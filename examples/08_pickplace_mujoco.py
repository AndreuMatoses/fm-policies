"""Pick-and-place with a Franka Panda in MuJoCo: from demonstrations to a closed-loop policy.

The example has the steps of a real robot project:
    1. A scripted expert makes demonstrations, saved in one HDF5 file.
    2. ChunkDataset + ChunkDiT + FlowTrainer -> a saved policy.
    3. The policy controls the robot in closed loop: success rate and a video.

The environment and the expert are in `pickplace_env.py`.
Run: uv run examples/08_pickplace_mujoco.py [--episodes 300] [--steps 10000]    (needs the `sim` extra)
"""

import argparse
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np
import torch
from pickplace_env import Expert, PickPlaceEnv

from fm_policies.checkpoint import load_policy, save_policy_config
from fm_policies.data.chunks import ChunkDataset, save_episodes
from fm_policies.models import ChunkDiT
from fm_policies.policies import RecedingPolicy, RTCPolicy
from fm_policies.trainers import FlowTrainer
from fm_policies.viz.animation import save_video

DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
OUT_DIR = Path(__file__).parent / "images" / Path(__file__).stem
DEMO_FILE = Path("data/pickplace_demos.h5")
T_CHUNK = 16  # actions that the model generates at one time (0.8 s at 20 Hz)
N_OBS_STEPS = 2  # observation frames that the model sees
N_ACTION_EXEC = 8  # actions that the robot executes before the policy plans again


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", type=int, default=300, help="number of demonstrations")
    parser.add_argument("--steps", type=int, default=10000, help="training steps")
    parser.add_argument("--eval-episodes", type=int, default=50)
    parser.add_argument("--absolute", action="store_true", help="absolute TCP targets (default: relative to the TCP)")
    parser.add_argument("--wandb", action="store_true")
    args = parser.parse_args()

    # 1. Demonstrations. An episode is {"obs": {name: (T, d)}, "action": {name: (T, d)}}.
    episodes = collect_demonstrations(args.episodes, seed=0)
    DEMO_FILE.parent.mkdir(exist_ok=True)
    save_episodes(DEMO_FILE, episodes, meta={"control_dt": PickPlaceEnv.control_dt})

    # 2. Dataset, model and training.
    # The dataset computes the normalization. It converts the fields with a name that ends in
    # "quat" to the 6D rotation representation.
    # By default the model learns the TCP targets relative to the TCP pose at the start of each
    # chunk, in the axes of the TCP. The policy converts its output back to absolute targets.
    relative = dict(relative_actions={"tcp_target_pos": "tcp_pos", "tcp_target_quat": "tcp_quat"},
                    relative_frame="tcp_quat")  # fmt: skip
    data = ChunkDataset.from_h5(DEMO_FILE, T_CHUNK, n_obs_steps=N_OBS_STEPS, val_fraction=0.05,
                                **({} if args.absolute else relative)).to(DEVICE)  # fmt: skip
    transform = data.transform
    print(f"Observation: {transform.obs_dim} numbers. Action: {transform.d_action} numbers for each step.")

    model_kwargs = dict(**transform.model_kwargs(), dim=256, depth=4, heads=8)
    trainer = FlowTrainer(data)
    trainer.train(ChunkDiT(**model_kwargs).to(DEVICE), num_steps=args.steps, batch_size=256, lr=4e-4,
                  use_wandb=args.wandb)  # fmt: skip
    save_policy_config(trainer.output_dir, model_kwargs, transform)

    # 3. Closed-loop evaluation, on start states that are not in the demonstrations (other seed).
    net, transform = load_policy(trainer.output_dir, DEVICE)
    policies = {
        "Receding": RecedingPolicy(net, transform, n_action_exec=N_ACTION_EXEC),
        "RTC": RTCPolicy(net, transform, n_action_exec=N_ACTION_EXEC, inference_delay=1),
    }
    OUT_DIR.mkdir(parents=True, exist_ok=True)
    for name, policy in policies.items():
        success_rate = evaluate(policy, args.eval_episodes, seed=1000, video_path=OUT_DIR / f"{name.lower()}.mp4")
        print(f"{name} policy: success rate {success_rate:.0%} in {args.eval_episodes} episodes")


def collect_demonstrations(num_episodes: int, seed: int) -> list[dict]:
    """Runs the scripted expert and keeps the episodes where it succeeds."""
    env = PickPlaceEnv(seed)
    episodes = []
    while len(episodes) < num_episodes:
        obs, expert = env.reset(), Expert(env)
        observations, actions = [], []
        while not expert.done:
            action = expert()
            observations.append(obs)
            actions.append(action)
            obs = env.step(action)
        if env.success():
            episodes.append({
                "obs": {name: np.stack([o[name] for o in observations]) for name in obs},
                "action": {name: np.stack([a[name] for a in actions]) for name in action},
            })  # fmt: skip
    print(
        f"Collected {num_episodes} demonstrations of {np.mean([len(e['obs']['tcp_pos']) for e in episodes]):.0f} steps"
    )
    return episodes


def evaluate(policy, num_episodes: int, seed: int, max_steps: int = 250, video_path=None) -> float:
    """Success rate of the policy. The first three episodes go to the video."""
    env = PickPlaceEnv(seed)
    successes, frames = 0, []
    for episode in range(num_episodes):
        obs = env.reset()
        policy.reset()
        for _ in range(max_steps):
            action = policy.step(obs)  # {name: tensor (1, d)} on the device of the policy
            obs = env.step({name: value[0].cpu().numpy() for name, value in action.items()})
            if video_path is not None and episode < 3:
                frames.append(env.render())
            if env.success():
                successes += 1
                break
    if frames:
        save_video(frames, video_path, fps=round(1 / env.control_dt))
        plt.imsave(video_path.with_suffix(".jpg"), frames[75])  # one image for the examples guide
    return successes / num_episodes


if __name__ == "__main__":
    main()
