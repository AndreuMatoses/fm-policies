"""Training loop and the flow matching losses.

A trainer owns a data sampler and a probability path. `data.sample(batch_size)` returns a dict:
    - "x1":   the data sample (necessary)
    - "y":    b (long) class label, optional
    - "obs":  b d_o observation, optional
    - "mask": optional, broadcasts over the loss; positions with 0 do not count
Hybrid data also has "tokens": b L (long), and optionally "token_mask": b L.
"""

import copy
import json
import math
import os
import platform
import random
import time
import uuid
from abc import ABC, abstractmethod
from collections import deque
from datetime import datetime, timedelta

import torch
import torch.nn as nn
import torch.nn.functional as F
from tqdm import tqdm

from fm_policies.models import drops_obs
from fm_policies.networks.dit import DiTLayer
from fm_policies.paths import GaussianPath, MaskedDiscretePath, ot_pair


def count_parameters(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters() if p.requires_grad)


def random_name() -> str:
    adjectives = ["autumn", "hidden", "bitter", "misty", "silent", "empty", "dry", "dark", "summer", "icy", "quiet"]
    fruits = ["apple", "banana", "pear", "plum", "orange", "persimmon", "tangerine", "durian", "jicama", "peach"]
    return f"{random.choice(adjectives)}-{random.choice(fruits)}-{str(uuid.uuid4())[:8]}"


class OptimizerGroup:
    """Several optimizers as one, with the part of the optimizer interface that `Trainer` uses."""

    def __init__(self, *optimizers: torch.optim.Optimizer):
        self.optimizers = optimizers

    @property
    def param_groups(self) -> list[dict]:
        return [group for opt in self.optimizers for group in opt.param_groups]

    def zero_grad(self, set_to_none: bool = True):
        for opt in self.optimizers:
            opt.zero_grad(set_to_none=set_to_none)

    def step(self):
        for opt in self.optimizers:
            opt.step()


def muon_adamw(model: nn.Module, lr: float, weight_decay: float = 1e-4) -> OptimizerGroup:
    """Muon for the weight matrices of the transformer layers (`DiTLayer`), AdamW for all other parameters.

    Muon (Jordan et al. 2024, https://kellerjordan.github.io/posts/muon/) makes each update of a weight
    matrix orthogonal. It is for the hidden matrices of a network only, so the input and output layers,
    the embeddings and the biases stay with AdamW. `adjust_lr_fn="match_rms_adamw"` (Liu et al. 2025,
    https://arxiv.org/abs/2502.16982) gives the Muon update the size of an AdamW update, so the two
    optimizers share one learning rate, one weight decay and one schedule.
    """
    assert hasattr(torch.optim, "Muon"), "this PyTorch version has no `torch.optim.Muon`"
    hidden = [p for m in model.modules() if isinstance(m, DiTLayer) for p in m.parameters() if p.ndim == 2]
    assert hidden, "Muon needs a model with transformer layers (`DiTLayer`)"
    hidden_ids = {id(p) for p in hidden}
    others = [p for p in model.parameters() if id(p) not in hidden_ids]
    return OptimizerGroup(
        torch.optim.Muon(hidden, lr=lr, weight_decay=weight_decay, adjust_lr_fn="match_rms_adamw"),
        torch.optim.AdamW(others, lr=lr, weight_decay=weight_decay),
    )


class RunClock:
    """Estimates the time that a training still needs.

    The time of a training has two parts: the steps (with the validation), and the checkpoints
    (the save and `on_checkpoint`, for example an evaluation in a simulator). A rate of steps
    alone gives a wrong estimate if `on_checkpoint` is slow, so the clock measures the two parts
    apart:
        remaining = steps left * seconds for each step  +  checkpoints left * seconds of a checkpoint
    The seconds for each step are the mean of the last `window` steps. The seconds of a
    checkpoint are those of the last checkpoint. Before the first checkpoint ends this number is
    not known: the estimate then has the steps only, and `checkpoints_unknown` says how many
    checkpoints it does not count.

    Args:
        - num_steps, ckpt_every: as in `Trainer.train` (a checkpoint at each multiple of
          `ckpt_every` after step 0, and at the last step).
        - window: number of steps for the step rate.
        - now: the time source, in seconds (for tests).
    """

    def __init__(self, num_steps: int, ckpt_every: int | None = None, window: int = 500, now=time.monotonic):
        self.num_steps, self.ckpt_every, self.now = num_steps, ckpt_every, now
        self.start = now()
        self.ckpt_total = 0.0  # seconds in all checkpoints so far
        self.ckpt_last = None  # seconds of the last checkpoint
        self._ckpt_start = None
        self._stamps = deque(maxlen=window + 1)  # (step, seconds of training without the checkpoints)
        self._step = None  # the last step, and the seconds that the steps after it need
        self._steps_seconds = None
        self.remaining = None  # seconds; None before the second step
        self.checkpoints_unknown = 0

    def checkpoints_left(self, step: int) -> int:
        """Number of checkpoints at the steps `step` ... `num_steps - 1`."""
        if step > self.num_steps - 1:
            return 0
        every = self.ckpt_every
        first, last = max(step, 1), self.num_steps - 2  # the multiples of `every` in this range
        periodic = max(0, last // every - (first - 1) // every) if every and last >= first else 0
        return periodic + 1  # and the last step

    def after_step(self, step: int) -> dict:
        """Call after the update of `step` and before its checkpoint. Returns the minutes since
        the start (`elapsed_min`) and, from the second call, the estimate `remaining_min`."""
        now = self.now()
        self._stamps.append((step, now - self.start - self.ckpt_total))
        out = {"elapsed_min": (now - self.start) / 60}
        (step0, t0), (step1, t1) = self._stamps[0], self._stamps[-1]
        if step1 > step0:
            self._step = step
            self._steps_seconds = (self.num_steps - 1 - step) * (t1 - t0) / (step1 - step0)
            self._estimate(self.checkpoints_left(step))
            out["remaining_min"] = self.remaining / 60
        return out

    def _estimate(self, checkpoints: int):
        """Sets `remaining` for the steps after the last step and this number of checkpoints."""
        known = self.ckpt_last is not None
        self.remaining = self._steps_seconds + (checkpoints * self.ckpt_last if known else 0.0)
        self.checkpoints_unknown = 0 if known else checkpoints

    def checkpoint_start(self):
        self._ckpt_start = self.now()

    def checkpoint_end(self):
        self.ckpt_last = self.now() - self._ckpt_start
        self.ckpt_total += self.ckpt_last
        if self._step is not None:  # the checkpoint of the last step is done
            self._estimate(self.checkpoints_left(self._step + 1))

    def finish_text(self) -> str | None:
        """The local time of the end of the training, "2026-01-31 14:05", or None if there is no
        estimate. If the duration of a checkpoint is not known yet, the text says how many
        checkpoints the time does not count: "2026-01-31 14:05 + 3 checkpoints"."""
        if self.remaining is None:
            return None
        text = (datetime.now() + timedelta(seconds=self.remaining)).strftime("%Y-%m-%d %H:%M")
        if self.checkpoints_unknown:
            text += f" + {self.checkpoints_unknown} checkpoint{'s' if self.checkpoints_unknown > 1 else ''}"
        return text


def masked_mean(values: torch.Tensor, mask: torch.Tensor | None) -> torch.Tensor:
    """Mean of `values` over the positions where `mask` is not zero (all positions without a mask)."""
    if mask is None:
        return values.mean()
    mask = mask.expand_as(values).float()
    return (values * mask).sum() / mask.sum().clamp(min=1)


class Trainer(ABC):
    """Base training loop: AdamW or Muon, warmup + cosine schedule, EMA weights, checkpoints, wandb.

    A subclass implements `get_train_loss`. It can also implement `get_val_loss` and `on_checkpoint`.
    """

    def __init__(self, use_autocast: bool = False):
        self.use_autocast = use_autocast  # bfloat16 autocast on CUDA: faster on recent GPUs
        self.model = None
        self.ema_model = None
        self.save_raw = False
        self.optimizer = "adamw"
        self.opt = None
        self.output_dir = None

    @abstractmethod
    def get_train_loss(self, batch_size: int) -> torch.Tensor | tuple[torch.Tensor, dict]:
        """Returns the loss, or the loss and a dict of scalars to log."""

    def get_val_loss(self, batch_size: int) -> dict | None:
        """Returns a dict of validation scalars to log, or None."""
        return None

    def on_checkpoint(self, step: int):
        """Called after each checkpoint, with the model in eval mode. Use it for evaluation plots."""

    @property
    def eval_model(self) -> nn.Module:
        """The weights for evaluation and sampling: the EMA copy if there is one."""
        return self.ema_model if self.ema_model is not None else self.model

    def get_optimizer(self, lr: float) -> torch.optim.Optimizer | OptimizerGroup:
        """The optimizer of `self.model` for `self.optimizer` ("adamw" or "muon")."""
        if self.optimizer == "muon":
            return muon_adamw(self.model, lr, weight_decay=1e-4)
        return torch.optim.AdamW(self.model.parameters(), lr=lr, weight_decay=1e-4)

    def forward(self, model: nn.Module, *args, **kwargs):
        """Model call, with autocast if it is on."""
        if self.use_autocast and args[0].is_cuda:
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                return model(*args, **kwargs)
        return model(*args, **kwargs)

    def save_checkpoint(self, step: int) -> str:
        """Saves the evaluation weights (see `eval_model`), and the raw weights too if `save_raw`."""
        path = os.path.join(self.output_dir, f"step_{step:06d}.pt")
        ema = self.ema_model.state_dict() if self.ema_model is not None else None
        raw = self.model.state_dict() if self.save_raw or ema is None else None
        torch.save({"step": step, "ema": ema, "model": raw}, path)
        return path

    def train(
        self,
        model: nn.Module,
        num_steps: int,
        batch_size: int,
        lr: float = 1e-3,
        optimizer: str = "adamw",
        warmup_steps: int = 500,
        cooldown_steps: int | None = None,
        use_ema: bool = True,
        ema_decay: float = 0.999,
        grad_clip: float | None = 1.0,
        ckpt_every: int | None = None,
        save_raw: bool = False,
        val_every: int = 250,
        output_dir: str = "runs",
        run_name: str | None = None,
        config: dict | None = None,
        use_wandb: bool = False,
        wandb_project: str = "fm-policies",
        wandb_entity: str | None = None,
        wandb_group: str | None = None,
        wandb_tags: list[str] | None = None,
    ) -> list[float]:
        """Trains `model` and returns the loss of each step.

        Args:
            - optimizer: "adamw", or "muon" for a model with transformer layers (see `muon_adamw`).
            - warmup_steps: linear warmup of the learning rate from 0.
            - cooldown_steps: cosine decay to 0 over the last steps. None = all steps after the warmup.
            - use_ema: keep an exponential moving average of the weights in `self.ema_model`.
            - grad_clip: maximum global gradient norm (None = off).
            - ckpt_every: save `step_XXXXXX.pt` at this interval. The last step is always saved.
            - save_raw: a checkpoint has the EMA weights only, which halves its size. True also
              saves the raw weights of the optimizer (without EMA, these are always saved).
            - config: JSON-able dict, saved as `config.json` in the run folder and sent to wandb.
            - wandb_entity: None uses the default entity of the logged-in user.
        """
        warmup_steps = min(warmup_steps, num_steps)
        if cooldown_steps is None:
            cooldown_steps = num_steps - warmup_steps
        assert warmup_steps + cooldown_steps <= num_steps, "warmup + cooldown exceed num_steps"

        assert optimizer in ("adamw", "muon")
        self.model, self.save_raw, self.optimizer = model, save_raw, optimizer
        print(f"Training {type(model).__name__} with {count_parameters(model):,} parameters")

        run_config = {
            "trainer": type(self).__name__, "model": type(model).__name__, "num_parameters": count_parameters(model),
            "num_steps": num_steps, "batch_size": batch_size, "lr": lr, "optimizer": optimizer,
            "warmup_steps": warmup_steps,
            "cooldown_steps": cooldown_steps, "use_ema": use_ema, "ema_decay": ema_decay, "grad_clip": grad_clip,
            "computer": platform.node(), **(config or {}),
        }  # fmt: skip
        wandb = None
        if use_wandb:
            import wandb

            wandb.init(project=wandb_project, entity=wandb_entity, group=wandb_group, name=run_name,
                       tags=wandb_tags, config=run_config, reinit="finish_previous")  # fmt: skip
            run_name = f"{wandb.run.name}-{wandb.run.id}"
        run_name = run_name or random_name()

        self.output_dir = os.path.join(output_dir, run_name)
        os.makedirs(self.output_dir, exist_ok=False)
        with open(os.path.join(self.output_dir, "config.json"), "w") as f:
            json.dump(run_config, f, indent=2)
        print(f"Run folder: {self.output_dir}")

        self.opt = self.get_optimizer(lr)
        self.ema_model = copy.deepcopy(model).eval().requires_grad_(False) if use_ema else None

        # Epochs: the samples drawn so far, divided by the number of different samples of the data.
        # The batches are random draws with replacement, so this is the mean number of times that
        # each sample was drawn, not an exact pass over the data.
        num_samples = getattr(getattr(self, "data", None), "num_samples", None)

        losses, val_text = [], ""
        clock = RunClock(num_steps, ckpt_every)
        model.train()
        pbar = tqdm(range(num_steps))
        for step in pbar:
            if step < warmup_steps:
                cur_lr = lr * (step + 1) / warmup_steps
            elif step >= num_steps - cooldown_steps:
                progress = (num_steps - step) / cooldown_steps  # 1 -> 0
                cur_lr = 0.5 * lr * (1 - math.cos(math.pi * progress))
            else:
                cur_lr = lr
            for group in self.opt.param_groups:
                group["lr"] = cur_lr

            self.opt.zero_grad(set_to_none=True)
            out = self.get_train_loss(batch_size)
            loss, metrics = out if isinstance(out, tuple) else (out, {})
            loss.backward()
            grad_norm = None
            if grad_clip is not None:
                grad_norm = float(torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip))
            self.opt.step()

            if self.ema_model is not None:
                # The decay warms up, so that the first checkpoints do not keep the init weights.
                decay = min(ema_decay, (1 + step) / (10 + step))
                with torch.no_grad():
                    for ema_p, p in zip(self.ema_model.parameters(), model.parameters()):
                        ema_p.lerp_(p, 1 - decay)
                    for ema_b, b in zip(self.ema_model.buffers(), model.buffers()):
                        ema_b.copy_(b)

            losses.append(float(loss.detach()))

            log = {"train/loss": losses[-1], "train/lr": cur_lr}
            epoch_text = ""
            if num_samples:
                log["train/epoch"] = (step + 1) * batch_size / num_samples
                epoch_text = f" epoch={log['train/epoch']:.1f}"
            log.update({f"train/{k}": float(v) for k, v in metrics.items()})
            if grad_norm is not None:
                log["train/grad_norm"] = grad_norm
            if val_every and step % val_every == 0:
                model.eval()
                with torch.no_grad():
                    val = self.get_val_loss(batch_size)
                model.train()
                if val is not None:
                    log.update({f"val/{k}": float(v) for k, v in val.items()})
                    val_text = f" val={log['val/loss']:.4f}" if "val/loss" in log else ""
            # The time so far and the estimate of the time left (see `RunClock`), as `time/...`.
            log.update({f"time/{k}": v for k, v in clock.after_step(step).items()})
            finish = clock.finish_text()
            end_text = f" end={finish[11:]}" if finish else ""
            pbar.set_description(f"loss={losses[-1]:.4f}{val_text} lr={cur_lr:.1e}{epoch_text}{end_text}")
            if wandb is not None:
                wandb.log(log, step=step)
                if finish and step % 50 == 0:  # a text column of the run table
                    wandb.run.summary["time/finish"] = finish

            last_step = step == num_steps - 1
            if last_step or (ckpt_every and step > 0 and step % ckpt_every == 0):
                model.eval()
                clock.checkpoint_start()
                self.save_checkpoint(step)
                self.on_checkpoint(step)
                clock.checkpoint_end()
                model.train()
                if wandb is not None and not last_step and clock.finish_text():
                    wandb.run.summary["time/finish"] = clock.finish_text()

        if wandb is not None:  # the real end, in place of the estimate
            wandb.run.summary["time/finish"] = datetime.now().strftime("%Y-%m-%d %H:%M")
            wandb.run.summary["time/remaining_min"] = 0.0
            wandb.run.summary["time/elapsed_min"] = (clock.now() - clock.start) / 60

        model.eval()
        return losses


class FlowTrainer(Trainer):
    """Conditional flow matching: regress the model on the target vector field of the path.

    Args:
        - data: sampler of the batch dict (see the module docstring).
        - path: the probability path, `LinearPath()` by default.
        - p_uncond: probability to replace the label by the null label. Necessary for
          classifier-free guidance at sampling time; 0 = off. The observation is not dropped,
          unless the model has `null_obs=True`.
        - p_attr_drop: for a model with attributes (`y`: b Q): probability to replace the label
          of each attribute alone by its null label. The model then learns each subset of the
          attributes, so it can be asked for some of them only. `p_uncond` drops all of them.
        - t_sampling: "uniform", or "logit_normal" which puts more samples near t = 0.5
          (Esser et al. 2024, https://arxiv.org/abs/2403.03206).
        - ot_coupling: pair the noise and the data of each batch with `paths.ot_pair`.
    """

    def __init__(self, data, path: GaussianPath | None = None, p_uncond: float = 0.0,
                 t_sampling: str = "uniform", ot_coupling: bool = False, use_autocast: bool = False,
                 p_attr_drop: float = 0.0):  # fmt: skip
        super().__init__(use_autocast)
        assert t_sampling in ("uniform", "logit_normal")
        self.data = data
        self.path = path or GaussianPath()
        self.p_uncond = p_uncond
        self.p_attr_drop = p_attr_drop
        self.t_sampling = t_sampling
        self.ot_coupling = ot_coupling

    def sample_t(self, batch_size: int, device) -> torch.Tensor:
        """Flow times t: b in [0, 1)."""
        if self.t_sampling == "logit_normal":
            return torch.sigmoid(torch.randn(batch_size, device=device))
        return torch.rand(batch_size, device=device)

    def drop_conditioning(self, batch: dict) -> dict:
        """The conditioning of a training batch, with the label replaced by the null label for a
        random part of the batch (CFG training). The observation stays. Only if the model has a
        "no observation" token, those samples also drop the observation (`obs_drop`)."""
        cond = {k: batch[k] for k in ("y", "obs") if k in batch}
        null = self.model.null_label
        has_y = "y" in cond and null is not None  # a model without labels ignores y
        if has_y and cond["y"].dim() == 2 and getattr(self, "p_attr_drop", 0.0) > 0:  # each attribute alone
            drop = torch.rand(cond["y"].shape, device=cond["y"].device) < self.p_attr_drop  # b Q
            cond["y"] = torch.where(drop, torch.as_tensor(null, device=drop.device), cond["y"])
        if self.p_uncond > 0:
            drop = torch.rand(batch["x1"].shape[0], device=batch["x1"].device) < self.p_uncond  # b
            if has_y:  # with attributes (y: b Q) the sample drops all of them
                rows = drop[:, None] if cond["y"].dim() == 2 else drop
                cond["y"] = torch.where(rows, torch.as_tensor(null, device=drop.device), cond["y"])
            if "obs" in cond and drops_obs(self.model):
                cond["obs_drop"] = drop
        return cond

    def loss(self, batch: dict, model: nn.Module, train: bool) -> torch.Tensor:
        x1 = batch["x1"]  # b ...
        cond = self.drop_conditioning(batch) if train else {k: batch[k] for k in ("y", "obs") if k in batch}
        t = self.sample_t(x1.shape[0], x1.device)  # b
        x0 = self.path.sample_x0(x1)
        if self.ot_coupling and train:
            x0 = ot_pair(x0, x1)
        xt = self.path.sample_xt(x0, x1, t)

        u_pred = self.forward(model, xt, t, **cond).float()
        u_target = self.path.target(x0, x1, t)
        return masked_mean(torch.square(u_pred - u_target), batch.get("mask"))

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        return self.loss(self.data.sample(batch_size), self.model, train=True)

    def get_val_loss(self, batch_size: int) -> dict | None:
        """Loss of the evaluation weights on the held-out split, if the sampler has `sample_val`."""
        batch = self.data.sample_val(batch_size) if hasattr(self.data, "sample_val") else None
        return None if batch is None else {"loss": self.loss(batch, self.eval_model, train=False)}


class MaskedDiscreteFlowTrainer(Trainer):
    """Masked discrete flow matching: cross-entropy of the clean tokens at the masked positions.

    Args:
        - data: sampler of the batch dict, with "x1": b L (long).
        - path: `MaskedDiscretePath`.
        - p_uncond: as in `FlowTrainer`.
        - token_weights: optional S weights, one for each token class. They change what the model
          learns: its prediction becomes proportional to weight * probability, so the sampler
          makes a token with a small weight too rarely. Use them only if you want that.
    """

    def __init__(self, data, path: MaskedDiscretePath, p_uncond: float = 0.0,
                 token_weights: torch.Tensor | None = None, use_autocast: bool = False):  # fmt: skip
        super().__init__(use_autocast)
        self.data = data
        self.path = path
        self.p_uncond = p_uncond
        self.token_weights = token_weights

    drop_conditioning = FlowTrainer.drop_conditioning

    def loss(self, batch: dict, model: nn.Module, train: bool) -> torch.Tensor:
        x1 = batch["x1"]  # b L
        cond = self.drop_conditioning(batch) if train else {k: batch[k] for k in ("y", "obs") if k in batch}
        t = torch.rand(x1.shape[0], device=x1.device)  # b
        xt = self.path.sample_xt(x1, t)

        logits = self.forward(model, xt, t, **cond).float()  # b L S
        ce = F.cross_entropy(logits.flatten(0, 1), x1.flatten(), reduction="none").view(x1.shape)  # b L
        weight = (xt == self.path.mask_index).float()
        if self.token_weights is not None:
            weight = weight * self.token_weights.to(x1.device)[x1]
        if "mask" in batch:
            weight = weight * batch["mask"]
        return (ce * weight).sum() / weight.sum().clamp(min=1)

    def get_train_loss(self, batch_size: int) -> torch.Tensor:
        return self.loss(self.data.sample(batch_size), self.model, train=True)

    def get_val_loss(self, batch_size: int) -> dict | None:
        batch = self.data.sample_val(batch_size) if hasattr(self.data, "sample_val") else None
        return None if batch is None else {"loss": self.loss(batch, self.eval_model, train=False)}


class HybridFlowTrainer(Trainer):
    """Hybrid flow matching: a continuous sample "x1" and a token sequence "tokens" in one model.

    The two parts have independent flow times. The loss is `cont + disc_loss_scale * disc`, with
    the losses of `FlowTrainer` and `MaskedDiscreteFlowTrainer`. Override `combine_losses` for
    another balance.

    Redondo Garcia, Matoses Gimenez and Alonso-Mora, "Learning Task and Motion Plans from Real
    Demonstrations with Hybrid Flow Matching" (2026), https://arxiv.org/abs/2610.04771
    """

    def __init__(self, data, disc_path: MaskedDiscretePath, path: GaussianPath | None = None, p_uncond: float = 0.0,
                 disc_loss_scale: float = 0.05, token_weights: torch.Tensor | None = None,
                 use_autocast: bool = False):  # fmt: skip
        super().__init__(use_autocast)
        self.data = data
        self.path = path or GaussianPath()
        self.disc_path = disc_path
        self.p_uncond = p_uncond
        self.disc_loss_scale = disc_loss_scale
        self.token_weights = token_weights

    drop_conditioning = FlowTrainer.drop_conditioning

    def combine_losses(self, cont: torch.Tensor, disc: torch.Tensor) -> torch.Tensor:
        return cont + self.disc_loss_scale * disc

    def loss(self, batch: dict, model: nn.Module, train: bool) -> tuple[torch.Tensor, dict]:
        x1, tokens1 = batch["x1"], batch["tokens"]  # b T d_a, b L
        cond = self.drop_conditioning(batch) if train else {k: batch[k] for k in ("y", "obs") if k in batch}
        t, t_d = torch.rand(2, x1.shape[0], device=x1.device)  # b each
        x0 = self.path.sample_x0(x1)
        xt = self.path.sample_xt(x0, x1, t)
        tokens_t = self.disc_path.sample_xt(tokens1, t_d)

        u_pred, logits = self.forward(model, xt, tokens_t, t, t_d, **cond)
        cont = masked_mean(torch.square(u_pred.float() - self.path.target(x0, x1, t)), batch.get("mask"))

        ce = F.cross_entropy(logits.float().flatten(0, 1), tokens1.flatten(), reduction="none").view(tokens1.shape)
        weight = (tokens_t == self.disc_path.mask_index).float()  # b L
        if self.token_weights is not None:
            weight = weight * self.token_weights.to(x1.device)[tokens1]
        if "token_mask" in batch:
            weight = weight * batch["token_mask"]
        disc = (ce * weight).sum() / weight.sum().clamp(min=1)
        return self.combine_losses(cont, disc), {"cont_loss": cont.detach(), "disc_loss": disc.detach()}

    def get_train_loss(self, batch_size: int) -> tuple[torch.Tensor, dict]:
        return self.loss(self.data.sample(batch_size), self.model, train=True)

    def get_val_loss(self, batch_size: int) -> dict | None:
        batch = self.data.sample_val(batch_size) if hasattr(self.data, "sample_val") else None
        if batch is None:
            return None
        loss, metrics = self.loss(batch, self.eval_model, train=False)
        return {"loss": loss, **metrics}
