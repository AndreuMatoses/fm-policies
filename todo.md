# To do

## Speed of the policy

Numbers from 2026-12-05, for the model size of example 08 (`ChunkDiT` with 4 layers and width 256,
a chunk of 16 actions, 2 observation frames with 6 fields, 10 integration steps). The GPU also ran
two training jobs at the time, so the numbers show where the time goes, not the best case.

| What | Time |
| --- | --- |
| One network call, batch 1 | 1.1 ms |
| One network call, batch 64 | 3.2 ms |
| One replan (10 network calls), batch 1 | 34 ms |
| One control step that only returns a stored action | 26 ms |
| One small copy from the CPU to the GPU | 4.3 ms |
| One small operation that stays on the GPU | 0.06 ms |

So most of the time of a control step is not the network. It is the copies to the GPU. On a GPU
with no other job a copy is much faster (not measured), but a robot often shares its GPU with a
camera model, so the busy case matters.

### 1. Copy the observation to the GPU one time for each replan

- **Now:** at each control step, the policy takes the observation fields one by one and copies
  each of them to the GPU (`ChunkTransform.encode`). With 6 fields that is 6 copies for each step.
  Each copy must wait for the GPU.
- **Why it is waste:** the policy needs the observation on the GPU only when it makes a new chunk.
  At the other steps it only has to remember the frame for the history.
- **Idea:** keep the last `n_obs_steps` frames where they arrive (usually the CPU). At a replan,
  join all fields and frames into one tensor, copy that tensor one time, then normalize on the GPU.
- **Where:** `RecedingPolicy._observe`, `ChunkTransform.encode`, `ChunkTransform.reference`.
- **Gain:** a step without a replan goes from 26 ms to almost nothing. A replan saves 5 of 6 copies
  (and the 2 extra copies of the reference pose with relative actions).
- **Take care of:** the masked reset, and observations that are already on the GPU (batched
  simulators), which must not get an extra copy.

### 2. Convert the chunk to physical actions one time

- **Now:** each control step takes one row of the stored chunk and converts it: it removes the
  normalization, turns the 6D rotation into a quaternion, and makes relative actions absolute.
  This is 0.35 ms for each step.
- **Idea:** convert the full chunk directly after the replan. Each step then only reads one row.
- **Where:** `RecedingPolicy.step` and `_physical`.
- **Gain:** 0.35 ms for each control step, and `plan()` costs nothing.

### 3. Make the observation tokens one time for each replan, in one operation

- **Now:** the model turns the observation into tokens with one small layer for each field of each
  history frame (12 small layers here), in a Python loop. It does this again at each of the 10
  integration steps, but the observation does not change during a replan.
- **Idea A:** compute the tokens one time for each replan and use them for all steps. This needs a
  split of the model call into "prepare the conditioning" and "run the transformer".
- **Idea B:** make the tokenizer one batched operation: pad all fields to the same length and use
  one weight tensor for all fields.
- **Where:** `ObsTokenizer.forward`, `Conditioner.tokens`, `ChunkDiT.forward`.
- **Gain:** the tokenizer is 0.17 ms of the 1.07 ms of a network call at batch 1 (16 %), and 6 % at
  batch 64.
- **Take care of:** guidance with a scale other than 1 needs the tokens of the real observation and
  of the null observation.

### 4. Run the full replan as one CUDA graph

- **The idea in plain words:** a replan is a fixed list of GPU operations: 10 times the network and
  one update of the sample. At batch 1, most of the time is not calculation. It is the cost to start
  each small GPU operation from Python, one after the other. A CUDA graph records the list one time
  and then replays it with one call.
- **Three ways to do it:**
  1. `torch.compile(net, mode="reduce-overhead")`. It uses CUDA graphs inside. This is the least
     code and a good first test of how much time the starts cost. It adds compile time at the start.
  2. `torch.cuda.graph` (class `torch.cuda.CUDAGraph`): record the loop of `Simulator.simulate`
     after some warm-up runs. The inputs go into fixed tensors, the graph replays, and the result is
     in a fixed output tensor.
  3. Warp, as `GraphedDecimation` in `flow_abstract_wm` does for the physics. The physics steps and
     the policy could then be one graph, if both use the same CUDA stream. Not tested: I do not know
     if the Warp capture records PyTorch operations.
- **Conditions:** fixed shapes (batch size, chunk length, number of steps); no Python decision
  inside the recorded part that depends on tensor values; no copy to the CPU inside; the noise of
  the SDE sampler comes from outside the graph.
- **How the code fits:** `_sample_chunk` is already a fixed loop, so the Euler sampler fits
  directly. RTC fits if the target and the weight are fixed tensors that get new values (now they
  switch between `None` and a tensor).
- **Gain:** not measured.

### 5. Do not compute again what is the same at each integration step

A second review measured one replan on the CPU, without a busy GPU. There the transformer is
86 to 92 % of the time, and these parts repeat work:

- **The modulation of each layer.** Each layer turns the conditioning vector into its scale, bias
  and gate with one large linear layer (`self.ada_ln(c)` in `DiTLayer`). With the default
  `obs_mode="xattn"`, that vector depends only on the flow time and the label, and the time grid of
  a policy is fixed. So the result is the same at each replan. Idea: compute it one time for the
  time grid and give it to the layers. Measured gain: 14 % of a replan at batch 1, 4 % at batch 64.
  It is not valid for `obs_mode="adaln"`, where the observation is in that vector.
- **The keys and values of the cross-attention.** The observation tokens are constant during a
  replan, but each layer projects them again at each step. Idea: a small cross-attention on
  `F.scaled_dot_product_attention` that keeps the projected tokens while the token tensor is the
  same. Gain: 6 %. It replaces `nn.MultiheadAttention`, so the names of the weights change.
- **The null inputs for guidance.** With a guidance scale other than 1, `_cat_null` builds the
  joined real and null observation again at each step. Idea: build it one time for each replan.
  Gain: 5 % at batch 1. This also makes idea A of item 3 possible with guidance.
- Items 3 and 5 together gave 27 % at batch 1 and 13 % at batch 64 in that review.

### 6. Small switches

- **`torch.inference_mode` in place of `torch.no_grad`** on `policy.step`: 7 % at batch 1 on the
  CPU. The returned actions can then not go into a gradient calculation later.
- **CPU threads:** for a policy on the CPU, `torch.set_num_threads(8)` was 20 % faster than the
  default of 16 threads on this machine. This is a setting of the user, not of the library.

### Order

Items 1 and 2 first: they are simple and remove the largest cost on a GPU. Then item 4 with
`torch.compile` as a quick measurement. Then items 3 and 5.

## Methods we decided to add later

- **RTC with the guidance of the paper** (`RTCPolicy(guidance="pigdm")`): the correction term with
  a vector-Jacobian product of the network, in place of the blend of `InpaintODE`. Note for it: with
  the blend, a weight between 0 and 1 acts harder with more integration steps (a weight of 0.5 moves
  the sample 82 % of the way with 10 steps and 98 % with 1000).
- **Check of the hybrid model on real data:** a comparison with `hybrid-flow-planning` needs a port
  of its dataset class and of its plan metrics.

## Design decisions to look at again

These are not bugs. They are choices that work now and that have a known weak point.

### 1. The "no observation" input for guidance is zeros

- **Now:** for classifier-free guidance, the model also learns without the conditioning. For the
  label it gets a special "null" label. For the observation it gets zeros.
- **Weak point:** after the normalization, zeros are the average observation, which is a real
  situation. So the model cannot tell "no observation" from "the average observation". (Rotation
  fields are an exception: zeros are not a valid rotation.)
- **Fix A, a learned "no observation" token:** the same idea as the null label. For a dropped
  sample, the model uses one learned vector in place of the observation tokens (or in place of the
  observation embedding with `obs_mode="adaln"`). The model must know which samples are dropped, so
  the trainer and the guidance code give it a mask (`obs_drop`: b, bool) in place of zeros.
  Places: `Conditioner`, `FlowTrainer.drop_conditioning`, `_cat_null` in `simulators.py`.
  About 25 lines. Old checkpoints then do not load.
- **Fix B, do not drop the observation:** drop only the label, and always give the observation.
  Guidance then makes the skill or goal stronger, but not the reaction to the observation. No null
  observation is necessary. One flag in the trainer.
- A and B answer two different questions (how to drop, and what to drop), so both can be done.

### 2. Short episodes get more samples for each step

- **Now:** a training sample picks an episode first, with equal chance, and then a step in it.
- **Weak point:** a step of a short episode is picked more often than a step of a long episode.
  The normalization uses all steps with equal weight, so the two do not agree exactly.
- **Other choice:** pick a step from all steps of all episodes with equal chance.

### 3. One mask drops the label and the observation together

- **Now:** with `p_uncond`, a sample loses its label and its observation at the same time.
- **Other choice:** two rates, one for the label and one for the observation. Guidance can then be
  on the label only. See fix B of item 1.

### 4. Token weights make a biased model

- **Now:** `token_weights` gives each token class a weight in the loss of the discrete trainers.
- **Weak point:** the model then learns `weight * probability`, not the probability. The sampler
  makes a token with a small weight too rarely.
- **Choice to make:** remove the option, or keep it for the cases where that effect is the goal.

### 5. Guidance on the logits of the discrete sampler

- **Now:** the sampler mixes the logits with and without the label, and picks the token from the
  result. The speed of the reveal does not change.
- **Other choice:** guidance on the rates (Nisonoff et al., https://arxiv.org/abs/2406.01572). The
  tokens have the same distribution, but guided positions are also revealed sooner.

### 6. "Trajectory for a given plan" has little training signal for long plans

- **Now:** the hybrid trainer picks the two flow times independently. To make a trajectory for a
  given plan, the model must have seen samples where all tokens of the plan are clean.
- **Weak point:** with independent times, that happens for 1 of (L + 1) samples, for a plan of L
  tokens. For long plans it is rare.
- **Other choice:** for a part of the batch, set the token time to 1 (all tokens clean), and for
  another part set the trajectory time to 1.

### 7. Start values of the positional encodings

- **Now:** the positional encodings of the transformer start as random values with a standard
  deviation of 1, as in the old code. The other embeddings start at 0.02.
- **Other choice:** 0.02 for all. This changes the training, so it needs a comparison run.
