"""Animations of the sampling process and of policy rollouts. Needs the `viz` extra.

The functions take recorded tensors, not models, so they work with any model and simulator:

    xs = simulator.simulate(x0, ts, return_trajectory=True)   # b nt ...
    animate_flow(xs, "flow.mp4", labels=y)

The output is an mp4 file. The ffmpeg binary comes from the `imageio-ffmpeg` package of the extra.
"""

import imageio_ffmpeg
import matplotlib.pyplot as plt
import numpy as np
import torch
from matplotlib.animation import FuncAnimation


def _save(fig, draw, frames: list, save_path, fps: int, hold: int = 10):
    """Renders `draw(frame)` for each frame, and holds the last frame for `hold` more frames."""
    plt.rcParams["animation.ffmpeg_path"] = imageio_ffmpeg.get_ffmpeg_exe()
    FuncAnimation(fig, draw, frames=frames + [frames[-1]] * hold).save(save_path, writer="ffmpeg", fps=fps)
    plt.close(fig)


def save_video(frames: list, save_path, fps: int = 20):
    """Writes camera images (H W 3, uint8) to an mp4 file."""
    height, width = frames[0].shape[:2]
    writer = imageio_ffmpeg.write_frames(str(save_path), (width, height), fps=fps)
    writer.send(None)  # starts the ffmpeg process
    for frame in frames:
        writer.send(np.ascontiguousarray(frame))
    writer.close()


def _limits(points: torch.Tensor, margin: float = 0.05) -> tuple:
    """Axis limits (xlim, ylim) that hold all points ... 2."""
    lo, hi = points.reshape(-1, 2).min(dim=0).values, points.reshape(-1, 2).max(dim=0).values
    pad = margin * (hi - lo)
    return (float(lo[0] - pad[0]), float(hi[0] + pad[0])), (float(lo[1] - pad[1]), float(hi[1] + pad[1]))


def animate_flow(xs: torch.Tensor, save_path, labels: torch.Tensor | None = None, every: int = 1, fps: int = 15):
    """The states of a flow on their way from noise to data, with one panel for each label.

    Args:
        - xs: b nt 2 (points) or b nt T 2 (curves), from `simulate(..., return_trajectory=True)`.
        - labels: b (long), optional.
        - every: draw each n-th integration step.
    """
    xs = xs.detach().cpu()
    labels = torch.zeros(len(xs), dtype=torch.long) if labels is None else labels.cpu()
    classes, nt = labels.unique().tolist(), xs.shape[1]
    xlim, ylim = _limits(xs[:, -1], margin=0.5)
    fig, axes = plt.subplots(1, len(classes), figsize=(5 * len(classes), 5), squeeze=False)

    def draw(i):
        for ax, label in zip(axes[0], classes):
            ax.clear()
            for x in xs[labels == label, i]:
                if xs.dim() == 4:
                    ax.plot(*x.T, linewidth=1)  # one curve T 2
                else:
                    ax.scatter(*x, s=6, color=f"C{label}")
            ax.set(xlim=xlim, ylim=ylim, aspect="equal", title=f"label {label}, t = {i / (nt - 1):.2f}")

    _save(fig, draw, sorted({*range(0, nt, every), nt - 1}), save_path, fps)


def animate_unmasking(tokens: torch.Tensor, mask_index: int, save_path, decode=None,
                      labels: torch.Tensor | None = None, every: int = 1, fps: int = 15):  # fmt: skip
    """The reveal process of a masked discrete flow. Masked tokens are grey squares on the top strip.

    Args:
        - tokens: b nt L (long), from `MaskedDiscreteSimulator.simulate(..., return_trajectory=True)`.
        - decode: maps tokens to plot values (default: the token index).
        - labels: b (long), optional, sets the color of each sequence.
    """
    tokens = tokens.detach().cpu()
    labels = torch.zeros(len(tokens), dtype=torch.long) if labels is None else labels.cpu()
    nt, L = tokens.shape[1:]
    values = (decode or (lambda x: x.float()))(tokens.clamp(max=mask_index - 1))  # b nt L
    lo, hi = float(values[:, -1].min()), float(values[:, -1].max())
    strip = hi + 0.1 * (hi - lo)
    position = torch.arange(L)
    fig, ax = plt.subplots(figsize=(8, 5))

    def draw(i):
        ax.clear()
        masked = tokens[:, i] == mask_index  # b L
        for sequence, hidden, label in zip(values[:, i], masked, labels):
            ax.scatter(position[hidden], torch.full((int(hidden.sum()),), strip), s=10, color="grey", marker="s")
            ax.scatter(position[~hidden], sequence[~hidden], s=14, color=f"C{label}", alpha=0.7)
            if not hidden.any():
                ax.plot(position, sequence, color=f"C{label}", alpha=0.5, linewidth=1)
        ax.set(ylim=(lo - 0.1 * (hi - lo), strip + 0.1 * (hi - lo)), xlabel="position",
               title=f"step {i}/{nt - 1}, {1 - masked.float().mean():.0%} revealed")  # fmt: skip

    _save(fig, draw, sorted({*range(0, nt, every), nt - 1}), save_path, fps)


def animate_policy(states: torch.Tensor, plans: list, save_path, goal: torch.Tensor | None = None,
                   weight: torch.Tensor | None = None, title: str = "", fps: int = 15):  # fmt: skip
    """A closed-loop rollout of a 2D policy: the executed path and the plan at each control step.

    The dashed grey line is the plan of the previous step. A plan that jumps away from it at a
    replan step is what causes jerky motion.

    Args:
        - states: (N + 1) 2, the executed states.
        - plans: N plans, each T_chunk 2 (the current chunk at that step, from `policy.plan()`).
        - goal: 2, optional.
        - weight: T_chunk, optional color of the plan points (for example `soft_mask` of RTC).
    """
    states = states.detach().cpu()
    plans = [plan.detach().cpu() for plan in plans]
    xlim, ylim = _limits(torch.cat([states, *plans]))
    fig, ax = plt.subplots(figsize=(7, 7))

    def draw(i):
        ax.clear()
        if i > 0:
            ax.plot(*plans[i - 1].T, "--", color="grey", alpha=0.5)
        ax.plot(*plans[i].T, color="grey", linewidth=1, alpha=0.5)
        colors = dict(color="tab:cyan") if weight is None else dict(c=weight.cpu(), cmap="coolwarm", vmin=0, vmax=1)
        ax.scatter(*plans[i].T, s=25, zorder=3, **colors)
        ax.plot(*states[: i + 2].T, ".-", color="tab:orange", linewidth=2, zorder=4)
        ax.plot(*states[i + 1], "o", color="tab:blue", markersize=12, zorder=5)
        if goal is not None:
            ax.plot(*goal.cpu(), "r*", markersize=16)
        ax.set(xlim=xlim, ylim=ylim, aspect="equal", title=f"{title} step {i + 1}/{len(plans)}")

    _save(fig, draw, list(range(len(plans))), save_path, fps)
