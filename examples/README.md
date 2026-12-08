# Examples

Each script is one file. `main()` at the top has the method: data, model, training, sampling. The
plot functions are below it. Read `main()` first.

Run a script from the repository root, for example `uv run examples/01_gmm_2d.py`. The plots go to
`examples/images/<script>/` and the checkpoints to `runs/`. Times are for one recent GPU.

## 01 · Gaussian mixture in 2D (20 s, also on a CPU)

![](images/01_gmm_2d/samples.jpg)

The smallest complete example. Look at:

- "ODE, guidance 2": each label gives its own mode.
- "ODE, no label": without a label, the model gives all modes.
- "SDE": the stochastic sampler gives the same distribution as the ODE.

Try: `guidance_scale=1.0` and `5.0`; 5 integration steps in place of 50; `sigma=3.0` for the SDE.

## 02 · MNIST with a DiT (3 min)

![](images/02_mnist_dit/samples.jpg)

One row for each digit. A larger guidance scale gives cleaner digits with less variety.

Try: `--steps 500` to see an early model; `HeunSimulator` with 20 steps in place of Euler with 100.

## 03 · Latent flow on MNIST (6 min)

![](images/03_mnist_latent_flow/samples.jpg)

A VAE compresses the images, and the flow model works on the latents. The example also shows how
to write a trainer with your own loss (`VAETrainer`) and your own data sampler (`LatentSampler`).

## 04 · Trajectories in 2D (1 min)

![](images/04_trajectories_2d/samples.jpg)

Full trajectories with a motion style as the label. The columns show the state on its way from
noise to data. `--animate` saves this as a video.

Try: `p_uncond=0.0` in the trainer and then `guidance_scale=2.0`, to see why guidance needs
`p_uncond > 0`.

## 05 · A chunk policy in closed loop (1 min) — start here for robot policies

![](images/05_chunked_policy_2d/closed_loop.jpg)

A point robot goes from the green dot to the red star. The policy does not see the phase of the
motion, only the state and the goal, so each new chunk can have another phase.

- Receding: the path has kinks where the policy plans again.
- RTC: each new chunk continues the previous one, so the path is smooth.
- Ensemble: the mean of many chunks is smooth, but it loses the style.

`--animate` saves a video of each policy with its plan at each step.

Try: `N_ACTION_EXEC = 15`; `inference_delay=3`; `decay="exp"` in `RTCPolicy`; `simulator="sde"`.

## 06 · Masked discrete flow (1 min)

![](images/06_masked_discrete_flow/samples.jpg)

Token sequences that start as all-mask. The panels compare the sampler options:

- Random order needs many steps (1000) to give clean curves, but it keeps the variety of the data.
- Confidence order is clean with 100 steps, but the curves are less diverse.
- Argmax gives one curve for each label.

`--animate` saves a video of the reveal process.

## 07 · Hybrid flow (1 min)

![](images/07_hybrid_flow/samples.jpg)

One model generates a plan (tokens) and the trajectory that executes it. The script prints three
numbers: how often the joint samples agree, and the quality of each part when the other is given.

Try: `time_mode="token"` in `HybridDiT`; `disc_loss_scale=0.5` in the trainer.

## 08 · Pick-and-place with a Franka Panda in MuJoCo (6 min, needs the `sim` extra)

![](images/08_pickplace_mujoco/goal_moves.webp)

The animation shows the trained policy in a test that is not in the script: the goal moves while
the arm carries the block, and the plan (yellow dots) follows it.

The steps of a real robot project: a scripted expert makes 300 demonstrations, they go into one
HDF5 file, a policy trains on them, and the policy controls the arm in closed loop. The script
prints the success rate on 50 start states that are not in the demonstrations, and it saves a
video of three episodes. With the default settings, both policy classes reach 100 %.

The observation has quaternions (TCP and block), and the action is a TCP pose target with a
quaternion and a gripper command. The dataset converts the quaternions to the 6D representation.
`pickplace_env.py` has the environment and the expert; replace it with your robot.

By default the model learns the TCP targets relative to the TCP pose at the start of each chunk,
and the policy converts them back to absolute targets. `--absolute` trains on the absolute targets.
Both settings reach 100 % here, because the base does not move.

Try: `--absolute`; `--episodes 30` to see the effect of few demonstrations; `N_OBS_STEPS = 1`;
`N_ACTION_EXEC = 16` (open loop for the full chunk).
