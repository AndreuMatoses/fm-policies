# fm-policies

Flow matching policies for robot learning: a small, hackable research library.

![Four demos of the library, as animations](examples/images/overview.webp)

*Made with this library, from left to right: samples that flow from noise to data, digit images
from noise, a chunk policy in closed loop (each plan starts as noise), and a pick-and-place policy
that follows a goal that moves.*

It has continuous flow matching (ODE and SDE sampling), masked discrete flow matching, hybrid
(discrete + continuous) flow matching, and closed-loop chunk policies (receding horizon,
real-time chunking, temporal ensemble). The code is short on purpose. Read it, copy from it and
change it.

Where the code comes from:

- Some of the basic flow matching parts (the probability paths, the simulators, the base of the
  training loop, and the DiT, VAE and U-Net blocks) are adapted from the lab code of Holderrieth
  and Erives, [An Introduction to Flow Matching and Diffusion Models](https://arxiv.org/abs/2506.02070)
  ([labs](https://github.com/eje24/iap-diffusion-labs)). Read these notes first if flow matching is
  new to you.
- The hybrid flow matching code (`HybridDiT`, `HybridFlowTrainer`, `HybridSimulator`) implements
  the method of Redondo Garcia, Matoses Gimenez and Alonso-Mora,
  [Learning Task and Motion Plans from Real Demonstrations with Hybrid Flow Matching](https://arxiv.org/abs/2610.04771).
- The other parts are written for this library: the chunk policies, the data transform and the
  dataset, relative actions, masked discrete flow matching, and the examples.

## Install

To work on the library or to run the examples:

```bash
git clone https://github.com/AndreuMatoses/fm-policies && cd fm-policies
uv sync --all-extras
uv run examples/01_gmm_2d.py
```

To use it in your project, add it as a git dependency and pin a tag:

```toml
[project]
dependencies = ["fm-policies"]

[tool.uv.sources]
fm-policies = { git = "https://github.com/AndreuMatoses/fm-policies", tag = "v0.1.0" }
# To change the library while you work on your project, use a local clone instead:
# fm-policies = { path = "../fm-policies", editable = true }
```

`uv.lock` records the exact commit, so your results stay reproducible. Keep project-specific code
in your project. Send general features back with a pull request.

Optional extras: `viz` (matplotlib and an ffmpeg binary for the mp4 animations), `wandb`, `sim` (MuJoCo, for example 08), `examples` (torchvision, for the MNIST examples).

## Quick start

```python
import torch
from fm_policies.data.toy import GMM
from fm_policies.models import MLPVectorField
from fm_policies.simulators import EulerSimulator, VectorFieldODE
from fm_policies.trainers import FlowTrainer

data = GMM(means=torch.tensor([[2.0, 0.0], [-2.0, 0.0]]), stds=torch.tensor([0.2, 0.2]))
model = MLPVectorField(dim=2, num_classes=2)

trainer = FlowTrainer(data, p_uncond=0.2)  # linear path by default
trainer.train(model, num_steps=2000, batch_size=256)

ode = VectorFieldODE(trainer.eval_model, guidance_scale=2.0)
x0 = torch.randn(500, 2)  # noise
x1 = EulerSimulator(ode).simulate(x0, torch.linspace(0, 1, 51), y=torch.zeros(500, dtype=torch.long))
```

A policy has the same parts, plus a transform between physical signals and model vectors:

```python
from fm_policies.checkpoint import load_policy
from fm_policies.policies import RTCPolicy

net, transform = load_policy("runs/my-run", device="cuda")
policy = RTCPolicy(net, transform, n_action_exec=8)
policy.reset()
action = policy.step({"state": state, "goal": goal})  # {name: B d} in, {name: B d} out
```

`RecedingPolicy` executes `n_action_exec` actions of a chunk and then makes a new chunk from the
new observation. `RTCPolicy` makes the new chunk agree with the part of the old one that is not
yet executed: use it when the inference has a real delay. With no delay it can lower the success,
because each executed action then depends on an older observation (in one test with a model of
several strategies: 61 % against 96 %).

## Conventions

| Symbol | Meaning |
| --- | --- |
| `x0` | noise sample, at flow time `t = 0` |
| `x1` | data sample, at flow time `t = 1` |
| `xt` | state on the path at time `t` |
| `u` | vector field (velocity); the model predicts it |
| `y` | class label (long) |
| `obs` | flat observation vector |

Diffusion papers use the opposite index: there, `x0` is the data.

Shape comments use these letters: `b` batch, `T` chunk steps, `d_a` action dimension, `d_o`
observation dimension, `n` tokens, `d` model width, `L` sequence length, `S` vocabulary size.
Flow time is always `t: b`.

Data samplers return a dict: `"x1"` and the optional `"y"`, `"obs"` and `"mask"`. If the batch has
a `"mask"`, the loss ignores the positions where it is 0.

A sampler of a finite data set has `num_samples`, the number of different samples (for a
`ChunkDataset`: one chunk for each step of each training episode). The trainer then shows and logs
`train/epoch`: the samples drawn so far divided by `num_samples`. The batches are random draws
with replacement, so an epoch is the mean number of times that each sample was drawn. Many epochs
with a validation loss that goes up show that the data set is too small.

The trainer also logs `time/elapsed_min` and `time/remaining_min`, and writes the local time of
the end of the training to the wandb summary as `time/finish` (a column of the run table). The
estimate counts the steps and the checkpoints apart (`RunClock`), so it stays correct with a slow
`on_checkpoint`, for example an evaluation in a simulator. The duration of a checkpoint is not
known before the first one ends: until then `time/finish` reads "14:05 + 3 checkpoints".

`y` and `obs` are the two conditioning inputs. `y` is a discrete label: what to do (a skill, a
digit, a motion style). `obs` is a continuous vector: the situation (robot state, object poses).

Classifier-free guidance: train with `p_uncond > 0`, then sample with `guidance_scale > 1`. The
library drops only the label for this, and the observation is always given. A model with
`num_classes=K` keeps one more embedding for the null label (`model.null_label = K`), and `y=None`
means the null label. If you also want guidance on the observation, build the model with
`null_obs=True`: it then learns a "no observation" token, and the trainer and the samplers drop
the observation together with the label.

Attributes: a sample can have several labels, one for each attribute (a question with a fixed set
of answers). Build the model with `num_classes=(K_1, ..., K_Q)` and give `y` with the shape b Q.
Each attribute is one cross-attention token, and each one alone can be "not given" (its null label
K_q). Train with `FlowTrainer(..., p_attr_drop=0.5)` to drop each attribute alone, so that the
model can be asked for a part of the attributes. In `ChunkDataset` the label of an episode is then
a list, and an episode can have a `weight` for data that is not balanced.

How the conditioning enters a DiT (arguments of `Conditioner`, accepted by `ChunkDiT`,
`DiscreteDiT` and `HybridDiT`):

| Argument | Default | Other option |
| --- | --- | --- |
| `obs_mode` | `"xattn"`: one token per observation field per history step, read by cross-attention | `"adaln"`: one vector through AdaLN |
| `time_mode` | `"adaln"`: time and label through AdaLN | `"token"`: time and label as cross-attention tokens |
| `null_obs` | `False`: the observation is never dropped | `True`: a learned "no observation" token, for guidance on the observation |

Checkpoints: `step_XXXXXX.pt` holds the EMA weights, which are the weights to sample from.
`train(save_raw=True)` adds the raw weights. `load_weights(model, run_dir, ema=True)` selects.

## Layout

```
src/fm_policies/
  paths.py        GaussianPath, LinearPath, MaskedDiscretePath, schedules
  models.py       MLPVectorField, DiTVectorField (images), ChunkDiT (action chunks),
                  DiscreteDiT (tokens), HybridDiT (chunk + tokens)
  networks/       building blocks: mlp.py, dit.py, vae.py, unet.py
  trainers.py     Trainer (loop, EMA, checkpoints, wandb), FlowTrainer,
                  MaskedDiscreteFlowTrainer, HybridFlowTrainer
  simulators.py   VectorFieldODE (guidance), InpaintODE, LangevinFlowSDE,
                  Euler / Heun / Euler-Maruyama, MaskedDiscreteSimulator, HybridSimulator
  policies.py     RecedingPolicy, RTCPolicy, EnsemblePolicy
  checkpoint.py   load_weights, save_policy_config, load_policy
  data/           samplers.py, chunks.py (ChunkTransform, ChunkDataset, HDF5), rotations.py,
                  toy.py, mnist.py
  viz/            animation.py: animate_flow, animate_unmasking, animate_policy
examples/         one script for each topic, see below
tests/            fast checks of the math, the shapes and one training step of each trainer
```

## Examples

| Script | Topic |
| --- | --- |
| `01_gmm_2d.py` | The smallest complete example: guidance, ODE and SDE sampling. Runs on a CPU. |
| `02_mnist_dit.py` | Image generation with a DiT. |
| `03_mnist_latent_flow.py` | A VAE, then flow matching on its latents. |
| `04_trajectories_2d.py` | Full-horizon trajectory generation with a style label. |
| `05_chunked_policy_2d.py` | **A chunk policy in closed loop** on a 2D point robot: dataset, training, saved policy, and the three policy classes. Start here for robot policies. |
| `06_masked_discrete_flow.py` | Masked discrete flow matching, and the sampler options. |
| `07_hybrid_flow.py` | A discrete plan and a continuous trajectory from one model. |
| `08_pickplace_mujoco.py` | A Franka Panda in MuJoCo: scripted demonstrations, the HDF5 file, training, and the closed-loop success rate with a video. |

[examples/README.md](examples/README.md) shows the result of each example and what to look at.

Each script writes its plots to `examples/images/<script>/` and its checkpoints to `runs/`.
Examples 04, 05 and 06 also save an animation with `--animate`. The animation functions take
recorded tensors, for example `animate_flow(simulator.simulate(x0, ts, return_trajectory=True), "flow.mp4")`.

## Your data

A demonstration episode is a dict of named signals, each a `(T, d)` array:

```python
episode = {"obs": {"tcp_pos": ..., "tcp_quat": ...}, "action": {"target_pos": ..., "gripper": ...}, "label": 0}
```

`ChunkDataset(episodes, T_chunk, n_obs_steps=2)` computes the normalization, converts fields with
a name that ends in `quat` to the 6D rotation representation, and samples action chunks with
observation history. `save_episodes` / `ChunkDataset.from_h5` store the episodes in one HDF5 file.
Its `transform` goes with the policy (`save_policy_config`), so deployment needs no dataset.
Example 08 shows all these steps with a simulated arm.

The normalization divides each number by its standard deviation in the training episodes. Two
cases need care:

- An observation that is constant in the data is only centered, because a division by a very
  small standard deviation makes sensor noise very large. `clip_obs=5` also limits each normalized
  observation number to 5 standard deviations. Use it for a signal that is almost always zero and
  has rare peaks, for example the speed of an object at a contact.
- An action keeps its real standard deviation, also when it is very small. The output of the model
  has a small error in normalized units, and the scale turns it into a command. With a scale of 1
  for an action that is always 0 in the data, that error becomes a real motion.
  `action_norm="range"` (the smallest and largest value become -1 and 1) and `action_norm="capped"`
  (the standard deviation, but no value more than 5 from 0) are other scales for the actions.

An episode can have `"valid_until"`: for each step, the step where a chunk that starts there stops
to count in the loss. Use it when the episode has an event that the observation at the start of
the chunk cannot show.

### Absolute or relative actions

By default the model learns the actions as the episodes give them, for example absolute TCP
targets in the base frame. With `relative_actions`, it learns them relative to the observed pose
at the start of each chunk:

```python
data = ChunkDataset(
    episodes,
    T_chunk,
    relative_actions={"tcp_target_pos": "tcp_pos", "tcp_target_quat": "tcp_quat"},
    relative_frame="tcp_quat",
)  # positions in the axes of the TCP; omit for base axes
```

The episodes and the output of the policy stay absolute: the dataset converts each sampled chunk,
and the policy converts its output back with the current observation.

- Absolute fits a fixed base with observations in the base frame. It has no drift.
- Relative to the chunk start fits a wrist camera, a mobile base, or data from several robots.
  With `relative_frame`, the actions do not depend on where the base is
  ([UMI](https://arxiv.org/abs/2402.10329)). Without it, they still depend on the direction of the
  base axes. For a policy that is fully independent of the base, the observation must also have
  no absolute poses.
  All actions of a chunk have the same reference, so the errors do not add up as they do with
  step-to-step deltas.

## Where to change things

- A new loss: subclass `Trainer` and write `get_train_loss` (see `03_mnist_latent_flow.py`).
- The optimizer: `trainer.train(..., optimizer="muon")` trains the weight matrices of the transformer
  layers with Muon and all other parameters with AdamW (`trainers.muon_adamw`). The default is AdamW.
  For another optimizer, override `Trainer.get_optimizer`.
- A new time distribution or noise-data pairing: override `FlowTrainer.sample_t` or `path.sample_x0`.
  Minibatch optimal transport pairing is built in: `FlowTrainer(ot_coupling=True)`.
- A new schedule: subclass `Schedule` and pass it to `GaussianPath`.
- A new sampler: subclass `ODE` or `Simulator`.
- Control of the policy noise: `policy.set_next_x0`, `policy.last_x0`, or override `_take_x0`. `noise_scale`
  below 1 gives chunks nearer to the most probable one.
- A constraint on discrete samples: the `logits_filter` argument of `MaskedDiscreteSimulator`.

## Development

```bash
uv run pytest          # a few seconds
uv run ruff format . && uv run ruff check .
```

Comments are short. Docstrings give tensor shapes. A method that comes from a paper cites it with a link.

## References

- Flow matching: Lipman et al. 2023, https://arxiv.org/abs/2210.02747
- Course notes: Holderrieth and Erives 2025, https://arxiv.org/abs/2506.02070
- Classifier-free guidance: Ho and Salimans 2022, https://arxiv.org/abs/2207.12598
- Minibatch optimal transport coupling: Tong et al. 2023, https://arxiv.org/abs/2302.00482
- DiT: Peebles and Xie 2023, https://arxiv.org/abs/2212.09748
- Discrete flow matching: Gat et al. 2024, https://arxiv.org/abs/2407.15595
- Hybrid flow matching: Redondo Garcia, Matoses Gimenez and Alonso-Mora 2026, "Learning Task and
  Motion Plans from Real Demonstrations with Hybrid Flow Matching", https://arxiv.org/abs/2610.04771
  ([project page](https://andreumatoses.github.io/research/hybrid-flow-planning))
- DiT-Block Policy: Dasari et al. 2024, https://arxiv.org/abs/2410.10088
- Diffusion Policy: Chi et al. 2023, https://arxiv.org/abs/2303.04137
- Confidence-order sampling (MaskGIT): Chang et al. 2022, https://arxiv.org/abs/2202.04200
- Real-time chunking: Black et al. 2025, https://arxiv.org/abs/2506.07339
- Replacement inpainting (imputation): Song et al. 2021, https://arxiv.org/abs/2011.13456
- Temporal ensemble (ACT): Zhao et al. 2023, https://arxiv.org/abs/2304.13705
- 6D rotations: Zhou et al. 2019, https://arxiv.org/abs/1812.07035

## License

MIT. Parts derive from the MIT-licensed lab code of Ezra Erives and Peter Holderrieth.
The Panda model in `examples/assets/panda/` comes from MuJoCo Menagerie and has the Apache-2.0
license (see the `LICENSE` file in that folder).
