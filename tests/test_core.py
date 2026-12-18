import numpy as np
import pytest
import torch

from fm_policies.data.chunks import ChunkDataset, ChunkTransform
from fm_policies.data.samplers import SequenceSampler, TrajectorySampler
from fm_policies.data.toy import GMM, make_trajectories, point_robot_episodes
from fm_policies.models import ChunkDiT, DiscreteDiT, DiTVectorField, MLPVectorField
from fm_policies.paths import CosineSchedule, GaussianPath, LinearPath, MaskedDiscretePath
from fm_policies.simulators import (
    EulerMaruyamaSimulator,
    EulerSimulator,
    HeunSimulator,
    InpaintODE,
    LangevinFlowSDE,
    MaskedDiscreteSimulator,
    VectorFieldODE,
)
from fm_policies.trainers import FlowTrainer, MaskedDiscreteFlowTrainer, muon_adamw


@pytest.mark.parametrize("path", [LinearPath(), GaussianPath(CosineSchedule())])
def test_path_identities(path):
    x0, x1 = torch.randn(8, 3, 2), torch.randn(8, 3, 2)
    zeros, ones, t = torch.zeros(8), torch.ones(8), torch.rand(8) * 0.9
    assert torch.allclose(path.sample_xt(x0, x1, zeros), x0, atol=1e-6)
    assert torch.allclose(path.sample_xt(x0, x1, ones), x1, atol=1e-6)
    # The target is the conditional vector field at xt.
    xt = path.sample_xt(x0, x1, t)
    assert torch.allclose(path.target(x0, x1, t), path.conditional_vector_field(xt, x1, t), atol=1e-4)
    # The score formula holds for the conditional field and the conditional score.
    u = path.conditional_vector_field(xt, x1, t)
    assert torch.allclose(path.score_from_vector_field(u, xt, t), path.conditional_score(xt, x1, t), atol=1e-3)


def test_linear_target():
    x0, x1 = torch.randn(4, 5), torch.randn(4, 5)
    assert torch.allclose(LinearPath().target(x0, x1, torch.rand(4)), x1 - x0)


def test_masked_path():
    path = MaskedDiscretePath(mask_index=7)
    x1 = torch.randint(0, 7, (16, 10))
    assert (path.sample_xt(x1, torch.zeros(16)) == 7).all()
    assert (path.sample_xt(x1, torch.ones(16)) == x1).all()


def test_model_shapes():
    b, t, y = 4, torch.rand(4), torch.randint(0, 3, (4,))
    assert MLPVectorField(2, num_classes=3)(torch.randn(b, 2), t, y=y).shape == (b, 2)
    assert MLPVectorField(2)(torch.randn(b, 2), t).shape == (b, 2)
    dit = DiTVectorField(img_size=8, patch_size=2, dim=32, depth=1, heads=2, num_classes=3)
    assert dit(torch.randn(b, 1, 8, 8), t, y=y).shape == (b, 1, 8, 8)
    chunk = ChunkDiT(T_chunk=6, d_action=3, dim=32, depth=1, heads=2, num_classes=3, obs_dim=5)
    assert chunk(torch.randn(b, 6, 3), t, y=y, obs=torch.randn(b, 5)).shape == (b, 6, 3)
    xattn = ChunkDiT(T_chunk=6, d_action=3, dim=32, depth=1, heads=2, obs_mode="xattn",
                     obs_slices=[("a", 0, 2), ("b", 2, 5)], n_obs_steps=2)  # fmt: skip
    assert xattn(torch.randn(b, 6, 3), t, obs=torch.randn(b, 10)).shape == (b, 6, 3)
    disc = DiscreteDiT(seq_len=6, vocab_size=5, dim=32, depth=1, heads=2, num_classes=3)
    assert disc(torch.randint(0, 6, (b, 6)), t, y=y).shape == (b, 6, 5)


def test_cfg_scale_one_is_conditional():
    net = MLPVectorField(2, num_classes=3).eval()
    xt, t, y = torch.randn(4, 2), torch.rand(4), torch.randint(0, 3, (4,))
    assert torch.allclose(VectorFieldODE(net, 1.0).drift_coefficient(xt, t, y=y), net(xt, t, y=y))
    # w = 0 gives the unconditional field, which is the field of the null label.
    assert torch.allclose(VectorFieldODE(net, 0.0).drift_coefficient(xt, t, y=y), net(xt, t), atol=1e-6)


def test_simulators_run():
    net = MLPVectorField(2).eval()
    ode, path, ts, x0 = VectorFieldODE(net), LinearPath(), torch.linspace(0, 1, 6), torch.randn(4, 2)
    assert EulerSimulator(ode).simulate(x0, ts).shape == (4, 2)
    assert HeunSimulator(ode).simulate(x0, ts, return_trajectory=True).shape == (4, 6, 2)
    sde = LangevinFlowSDE(ode, path, sigma=0.5)
    assert EulerMaruyamaSimulator(sde).simulate(x0, ts).isfinite().all()
    # sigma = 0 gives the ODE.
    assert torch.allclose(EulerMaruyamaSimulator(LangevinFlowSDE(ode, path, 0.0)).simulate(x0, ts),
                          EulerSimulator(ode).simulate(x0, ts), atol=1e-5)  # fmt: skip


def test_inpaint_weight_one_reaches_target():
    ode = InpaintODE(VectorFieldODE(MLPVectorField(2).eval()), LinearPath())
    target = torch.randn(4, 2)
    ode.set_inpaint(target, torch.tensor([1.0, 0.0]))
    x = EulerSimulator(ode).simulate(torch.randn(4, 2), torch.linspace(0, 1, 11))
    assert torch.allclose(x[:, 0], target[:, 0], atol=1e-4)


@pytest.mark.parametrize("order", ["random", "confidence"])
def test_masked_simulator_reveals_all(order):
    net, path = DiscreteDiT(seq_len=8, vocab_size=5, dim=32, depth=1, heads=2).eval(), MaskedDiscretePath(5)
    sim = MaskedDiscreteSimulator(net, path, order=order, remask_every=2)
    x = sim.simulate(torch.full((4, 8), 5), torch.linspace(0, 1, 9))
    assert (x < 5).all()


def test_samplers():
    trajs = [make_trajectories(kind, 3, 20) for kind in ("sin", "square", "spiral")]
    batch = TrajectorySampler(trajs, return_mask=True).sample(5)
    assert batch["x1"].shape == (5, 20, 2) and batch["mask"].shape == (5, 20, 1)
    batch = ChunkDataset(point_robot_episodes(trajs), T_chunk=8).sample(5)
    assert batch["x1"].shape == (5, 8, 2) and batch["obs"].shape == (5, 4) and batch["y"].shape == (5,)
    batch = SequenceSampler([[torch.arange(6)], [torch.zeros(6)]]).sample(5)
    assert batch["x1"].shape == (5, 6) and batch["x1"].dtype == torch.long


def test_num_samples_for_the_epochs():
    trajs = [make_trajectories("sin", 4, 20), make_trajectories("square", 3, 20)]
    assert TrajectorySampler(trajs).num_samples == 7
    # one chunk for each step of each training episode; a held-out episode does not count
    episodes = point_robot_episodes([make_trajectories("sin", 4, 20)])
    lengths = [len(next(iter(episode["action"].values()))) for episode in episodes]
    assert ChunkDataset(episodes, T_chunk=8).num_samples == sum(lengths)
    held_out = ChunkDataset(episodes, T_chunk=8, val_fraction=0.25)
    assert held_out.num_samples == sum(lengths) - lengths[0]  # equal lengths: one episode less
    assert getattr(GMM(means=torch.zeros(1, 2), stds=torch.ones(1)), "num_samples", None) is None


def test_flow_trainer(tmp_path):
    data = GMM(torch.tensor([[2.0, 0.0], [-2.0, 0.0]]), torch.tensor([0.2, 0.2]))
    model = MLPVectorField(2, hidden_dim=32, num_classes=2)
    trainer = FlowTrainer(data, p_uncond=0.2)
    losses = trainer.train(model, num_steps=20, batch_size=64, warmup_steps=5, output_dir=str(tmp_path))
    assert len(losses) == 20 and all(torch.isfinite(torch.tensor(losses)))
    assert (tmp_path / trainer.output_dir.split("/")[-1] / "step_000019.pt").exists()


def test_muon_for_the_transformer_layers(tmp_path):
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8, return_mask=True)
    model = ChunkDiT(T_chunk=8, d_action=2, dim=32, depth=1, heads=2, num_classes=1, obs_dim=4)
    muon, adamw = muon_adamw(model, lr=1e-3).optimizers
    names = {id(p): name for name, p in model.named_parameters()}
    muon_names = [names[id(p)] for group in muon.param_groups for p in group["params"]]
    # the matrices of the transformer layers only; the input, the output and the biases go to AdamW
    assert muon_names and all(name.startswith("dit.layers.") for name in muon_names)
    adamw_names = [names[id(p)] for group in adamw.param_groups for p in group["params"]]
    assert "in_proj.weight" in adamw_names and "dit.layers.0.ff.fc.bias" in adamw_names
    assert len(muon_names) + len(adamw_names) == len(names)

    before = {name: p.detach().clone() for name, p in model.named_parameters()}
    trainer = FlowTrainer(data, p_uncond=0.1)
    losses = trainer.train(model, num_steps=3, batch_size=8, optimizer="muon", output_dir=str(tmp_path))
    assert all(torch.isfinite(torch.tensor(losses)))
    assert not torch.equal(before["dit.layers.0.ff.fc.weight"], model.dit.layers[0].ff.fc.weight)  # Muon
    assert not torch.equal(before["in_proj.weight"], model.in_proj.weight)  # AdamW
    with pytest.raises(AssertionError):  # a model with no transformer layer
        muon_adamw(MLPVectorField(2, hidden_dim=32), lr=1e-3)


def test_chunk_and_discrete_trainers(tmp_path):
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8, return_mask=True)
    model = ChunkDiT(T_chunk=8, d_action=2, dim=32, depth=1, heads=2, num_classes=1, obs_dim=4)
    FlowTrainer(data, p_uncond=0.1).train(model, num_steps=3, batch_size=8, output_dir=str(tmp_path))

    data = SequenceSampler([[torch.randint(0, 5, (6,)) for _ in range(4)]])
    model = DiscreteDiT(seq_len=6, vocab_size=5, dim=32, depth=1, heads=2, num_classes=1)
    trainer = MaskedDiscreteFlowTrainer(data, MaskedDiscretePath(5), p_uncond=0.1, token_weights=torch.ones(5))
    trainer.train(model, num_steps=3, batch_size=8, output_dir=str(tmp_path))


def test_hybrid(tmp_path):
    from fm_policies.data.toy import WaypointPlans
    from fm_policies.models import HybridDiT
    from fm_policies.simulators import HybridSimulator
    from fm_policies.trainers import HybridFlowTrainer

    data, path = WaypointPlans(num_samples=16, T=12), MaskedDiscretePath(5)
    batch = data.sample(4)
    assert batch["x1"].shape == (4, 12, 2) and batch["tokens"].shape == (4, 4)
    assert torch.allclose(batch["x1"][:, 0], batch["obs"], atol=1e-5)  # starts at the observed start
    model = HybridDiT(T_chunk=12, d_action=2, seq_len=4, vocab_size=5, dim=32, depth=1, heads=2, obs_dim=2)
    HybridFlowTrainer(data, path, p_uncond=0.1).train(model, num_steps=3, batch_size=8, output_dir=str(tmp_path))

    simulator, ts = HybridSimulator(model.eval(), path, guidance_scale=2.0), torch.linspace(0, 1, 6)
    noise, masked = torch.randn(4, 12, 2), torch.full((4, 4), 5)
    x, tokens = simulator.simulate(noise, masked, ts, obs=batch["obs"])
    assert x.shape == (4, 12, 2) and (tokens < 5).all()
    x, tokens = simulator.simulate(noise, batch["tokens"], ts, tokens_fixed=True, obs=batch["obs"])
    assert torch.equal(tokens, batch["tokens"])


@pytest.mark.parametrize("obs_mode", ["xattn", "adaln"])
@pytest.mark.parametrize("time_mode", ["adaln", "token"])
def test_conditioning_modes(obs_mode, time_mode):
    from fm_policies.models import HybridDiT

    b, t = 4, torch.rand(4)
    cond = dict(num_classes=3, obs_dim=10, n_obs_steps=2, obs_mode=obs_mode, time_mode=time_mode)
    y, obs = torch.randint(0, 3, (b,)), torch.randn(b, 10)
    chunk = ChunkDiT(T_chunk=6, d_action=3, dim=32, depth=1, heads=2, **cond)
    assert chunk(torch.randn(b, 6, 3), t, y=y, obs=obs).shape == (b, 6, 3)
    assert chunk(torch.randn(b, 6, 3), t).shape == (b, 6, 3)  # null label and null observation
    disc = DiscreteDiT(seq_len=6, vocab_size=5, dim=32, depth=1, heads=2, **cond)
    assert disc(torch.randint(0, 6, (b, 6)), t, y=y, obs=obs).shape == (b, 6, 5)
    hybrid = HybridDiT(T_chunk=6, d_action=3, seq_len=4, vocab_size=5, dim=32, depth=1, heads=2, **cond)
    u, logits = hybrid(torch.randn(b, 6, 3), torch.randint(0, 6, (b, 4)), t, torch.rand(b), y=y, obs=obs)
    assert u.shape == (b, 6, 3) and logits.shape == (b, 4, 5)


def test_checkpoint_weights(tmp_path):
    from fm_policies.checkpoint import load_weights

    data = GMM(torch.tensor([[2.0, 0.0], [-2.0, 0.0]]), torch.tensor([0.2, 0.2]))
    trainer = FlowTrainer(data)
    trainer.train(MLPVectorField(2, hidden_dim=8), num_steps=2, batch_size=8, output_dir=str(tmp_path / "a"))
    checkpoint = torch.load(trainer.save_checkpoint(1))
    assert checkpoint["ema"] is not None and checkpoint["model"] is None  # EMA only by default
    load_weights(MLPVectorField(2, hidden_dim=8), trainer.output_dir)

    trainer.train(MLPVectorField(2, hidden_dim=8), num_steps=2, batch_size=8, output_dir=str(tmp_path / "b"),
                  save_raw=True)  # fmt: skip
    load_weights(MLPVectorField(2, hidden_dim=8), trainer.output_dir, ema=False)


def test_ot_pair(tmp_path):
    from fm_policies.paths import ot_pair

    x0, x1 = torch.randn(64, 3, 2), torch.randn(64, 3, 2)
    paired = ot_pair(x0, x1)
    assert torch.equal(paired.flatten(1).sort(dim=0).values, x0.flatten(1).sort(dim=0).values)  # a permutation
    assert (paired - x1).square().sum() < (x0 - x1).square().sum()
    assert torch.allclose(ot_pair(x1[torch.randperm(64)], x1), x1)  # equal sets are matched exactly

    data = GMM(torch.tensor([[2.0, 0.0], [-2.0, 0.0]]), torch.tensor([0.2, 0.2]))
    FlowTrainer(data, ot_coupling=True).train(
        MLPVectorField(2, 8), num_steps=2, batch_size=16, output_dir=str(tmp_path)
    )


def test_animations(tmp_path):
    plt = pytest.importorskip("matplotlib.pyplot")
    pytest.importorskip("imageio_ffmpeg")
    plt.switch_backend("Agg")
    from fm_policies.policies import soft_mask
    from fm_policies.viz.animation import animate_flow, animate_policy, animate_unmasking

    animate_flow(torch.randn(4, 3, 2), tmp_path / "points.mp4", labels=torch.tensor([0, 0, 1, 1]))
    animate_flow(torch.randn(4, 3, 5, 2), tmp_path / "curves.mp4")
    tokens = torch.tensor([[[5, 5, 5], [1, 5, 5], [1, 2, 3]]])  # 1 sequence, 3 steps, mask token 5
    animate_unmasking(tokens, 5, tmp_path / "tokens.mp4")
    animate_policy(torch.randn(4, 2), [torch.randn(6, 2) for _ in range(3)], tmp_path / "policy.mp4",
                   goal=torch.zeros(2), weight=soft_mask(6, 2, 1))  # fmt: skip
    assert all((tmp_path / f"{name}.mp4").stat().st_size > 0 for name in ("points", "curves", "tokens", "policy"))


def test_confidence_order_follows_the_schedule():
    """With more steps than tokens, the reveals are still spread over all steps."""
    net, path = DiscreteDiT(seq_len=10, vocab_size=5, dim=32, depth=1, heads=2).eval(), MaskedDiscretePath(5)
    simulator = MaskedDiscreteSimulator(net, path, order="confidence")
    states = simulator.simulate(torch.full((1, 10), 5), torch.linspace(0, 1, 41), return_trajectory=True)
    revealed = (states[0] != 5).sum(dim=-1)  # after each step
    expected = (torch.linspace(0, 1, 41) * 10).round()
    assert (revealed - expected).abs().max() <= 1


def test_hybrid_fills_the_last_masks():
    from fm_policies.models import HybridDiT
    from fm_policies.simulators import HybridSimulator

    net = HybridDiT(T_chunk=6, d_action=2, seq_len=8, vocab_size=5, dim=32, depth=1, heads=2).eval()
    simulator = HybridSimulator(net, MaskedDiscretePath(5))
    _, tokens = simulator.simulate(torch.randn(4, 6, 2), torch.full((4, 8), 5), torch.linspace(0, 0.8, 6))
    assert (tokens < 5).all()


## Classifier-free guidance: only the label is dropped, unless the model has a "no observation" token


def random_chunk_model(**conditioning):
    """A ChunkDiT with random weights. The default start values make it ignore its conditioning."""
    net = ChunkDiT(T_chunk=6, d_action=3, dim=32, depth=1, heads=2, obs_dim=5, **conditioning).eval()
    for p in net.parameters():
        torch.nn.init.normal_(p, std=0.2)
    return net


@pytest.mark.parametrize("obs_mode", ["xattn", "adaln"])
def test_guidance_keeps_the_observation(obs_mode):
    net = random_chunk_model(num_classes=3, obs_mode=obs_mode)
    xt, t, y, obs = torch.randn(4, 6, 3), torch.rand(4), torch.randint(0, 3, (4,)), torch.randn(4, 5)
    guided = VectorFieldODE(net, 2.5).drift_coefficient(xt, t, y=y, obs=obs)
    expected = -1.5 * net(xt, t, obs=obs) + 2.5 * net(xt, t, y=y, obs=obs)  # the null pass has the same obs
    assert torch.allclose(guided, expected, atol=1e-4)
    # Without a label there is nothing to drop, so guidance does nothing.
    assert torch.allclose(VectorFieldODE(net, 2.5).drift_coefficient(xt, t, obs=obs), net(xt, t, obs=obs), atol=1e-5)

    trainer = FlowTrainer(None, p_uncond=1.0)
    trainer.model = net
    cond = trainer.drop_conditioning({"x1": xt, "y": y, "obs": obs})
    assert (cond["y"] == net.null_label).all() and torch.equal(cond["obs"], obs) and "obs_drop" not in cond


@pytest.mark.parametrize("obs_mode", ["xattn", "adaln"])
def test_null_observation_token(obs_mode):
    net = random_chunk_model(obs_mode=obs_mode, null_obs=True)
    xt, t, obs, other = torch.randn(4, 6, 3), torch.rand(4), torch.randn(4, 5), torch.randn(4, 5)
    drop = torch.tensor([True, False, True, False])
    out, out_other = net(xt, t, obs=obs, obs_drop=drop), net(xt, t, obs=other, obs_drop=drop)
    assert torch.allclose(out[drop], out_other[drop], atol=1e-5)  # a dropped sample does not see its observation
    assert not torch.allclose(out[~drop], out_other[~drop], atol=1e-3)
    assert torch.allclose(net(xt, t)[drop], out[drop], atol=1e-5)  # obs=None is "no observation" for all

    # Guidance now also works without labels: the null pass has no observation.
    guided = VectorFieldODE(net, 2.0).drift_coefficient(xt, t, obs=obs)
    assert torch.allclose(guided, 2.0 * net(xt, t, obs=obs) - net(xt, t), atol=1e-4)

    trainer = FlowTrainer(None, p_uncond=1.0)
    trainer.model = net
    assert trainer.drop_conditioning({"x1": xt, "obs": obs})["obs_drop"].all()


def test_run_clock_counts_the_steps_and_the_checkpoints_apart():
    from fm_policies.trainers import RunClock

    now = [0.0]
    clock = RunClock(num_steps=100, ckpt_every=40, window=10, now=lambda: now[0])
    # checkpoints at the steps 40, 80 and 99
    assert [clock.checkpoints_left(s) for s in (0, 40, 41, 80, 81, 99, 100)] == [3, 3, 2, 2, 1, 1, 0]
    assert RunClock(10).checkpoints_left(0) == 1 and RunClock(10, 20).checkpoints_left(3) == 1
    assert RunClock(41, 40).checkpoints_left(0) == 1  # step 40 is the last step: one checkpoint

    assert "remaining_min" not in clock.after_step(0)  # one step gives no rate
    for step in range(1, 41):
        now[0] += 2.0  # 2 s for each step
        out = clock.after_step(step)
    # 59 steps left; the duration of a checkpoint is not known yet
    assert abs(out["remaining_min"] * 60 - 59 * 2.0) < 1e-6 and clock.checkpoints_unknown == 3
    assert clock.finish_text().endswith(" + 3 checkpoints")

    clock.checkpoint_start()
    now[0] += 300.0  # a slow checkpoint
    clock.checkpoint_end()
    assert abs(clock.remaining - (59 * 2.0 + 2 * 300.0)) < 1e-6 and clock.checkpoints_unknown == 0
    assert "checkpoint" not in clock.finish_text()

    now[0] += 2.0
    out = clock.after_step(41)  # the checkpoint is not in the rate of the steps
    assert abs(out["remaining_min"] * 60 - (58 * 2.0 + 2 * 300.0)) < 1e-6
    assert abs(out["elapsed_min"] * 60 - (41 * 2.0 + 300.0)) < 1e-6

    for step in range(42, 100):
        now[0] += 4.0  # the steps are slower now: the rate follows in `window` steps
        out = clock.after_step(step)
        if step == 80:
            clock.checkpoint_start()
            now[0] += 100.0
            clock.checkpoint_end()
            assert abs(clock.remaining - (19 * 4.0 + 100.0)) < 1e-6
    assert abs(out["remaining_min"] * 60 - 100.0) < 1e-6  # the last checkpoint only
    clock.checkpoint_start()
    now[0] += 90.0
    clock.checkpoint_end()
    assert clock.remaining == 0.0


def test_chunk_dataset_cuts_a_chunk_at_valid_until():
    from fm_policies.data.chunks import ChunkDataset

    def episode(limit):
        ep = {"obs": {"q": np.zeros((12, 2), np.float32)}, "action": {"a": np.ones((12, 2), np.float32)}}
        if limit is not None:
            ep["valid_until"] = limit
        return ep

    limit = np.full(12, 2**30)
    limit[:5] = 5  # an event at step 5: a chunk from step 0 to 4 counts before step 5 only
    data = ChunkDataset([episode(limit), episode(None)], T_chunk=4, normalize=False)
    assert data.has_limit
    torch.manual_seed(0)
    batch = data.sample(4000)
    mask = batch["mask"][..., 0]  # b T_chunk
    assert mask.shape == (4000, 4) and mask[:, 0].all()  # the first step of a chunk always counts
    assert 0 < (~mask).float().mean() < 0.2  # only the chunks that cross the event are cut
    counts = set(mask.sum(dim=1).tolist())
    assert counts == {1, 2, 3, 4}  # a chunk from step 4, 3, 2, and from another step
    assert "mask" not in ChunkDataset([episode(None)], T_chunk=4, normalize=False).sample(8)


def test_clip_obs_action_range_and_fourier():
    """A rare peak stays in the limit, an action fills -1 to 1, and both survive the manifest."""
    rng = np.random.default_rng(0)
    episodes = []
    for _ in range(4):
        speed = np.zeros((30, 1))
        speed[rng.integers(30)] = 5.0  # one peak in 30 steps
        obs = {"x_pos": rng.normal(size=(30, 2)), "x_vel": speed}
        episodes.append({"obs": obs, "action": {"move": rng.uniform(-3, 1, size=(30, 2))}})
    data = ChunkDataset(episodes, 8, clip_obs=3.0, action_norm="range")
    batch = data.sample(256)
    assert batch["obs"].abs().max() <= 3.0
    assert batch["x1"].abs().max() <= 1.0 + 1e-5
    again = ChunkTransform.from_manifest(data.transform.to_manifest())
    raw = {"x_pos": torch.zeros(1, 2), "x_vel": torch.full((1, 1), 5.0)}
    assert torch.allclose(again.normalize_obs(raw), data.transform.normalize_obs(raw))
    assert "clip_obs" not in ChunkDataset(episodes, 8).transform.to_manifest()
    net = ChunkDiT(**again.model_kwargs(), dim=32, depth=1, heads=2, obs_freqs=4)
    assert net(batch["x1"], torch.rand(256), None, batch["obs"]).shape == batch["x1"].shape


def test_capped_action_scale():
    """A rare large action stays in 5 units; an action with no peaks keeps its std."""
    rng = np.random.default_rng(0)
    rare = np.zeros((2000, 1))
    rare[7] = 0.1
    move = np.concatenate([rare, rng.uniform(-1, 1, size=(2000, 1))], axis=1)
    episode = {"obs": {"x": rng.normal(size=(2000, 1))}, "action": {"move": move}}
    scale = {}
    for norm in ("std", "capped"):
        data = ChunkDataset([episode], 8, action_norm=norm)
        scale[norm] = data.transform.encode("action", {"move": move}).abs().amax(dim=0)
    assert scale["std"][0] > 20 and scale["capped"][0] <= 5.01
    assert torch.allclose(scale["std"][1], scale["capped"][1])


def test_constant_action_stays_constant():
    """An action that is almost constant in the data keeps its small scale: an output error of
    the model does not become a command. A constant observation is only centered."""
    rng = np.random.default_rng(0)
    still = np.concatenate([1e-5 * rng.normal(size=(500, 1)), np.zeros((500, 1))], axis=1)
    episode = {"obs": {"x": np.ones((500, 1))}, "action": {"move": still}}
    for norm in ("std", "capped", "range"):
        transform = ChunkDataset([episode], 8, action_norm=norm).transform
        command = transform.decode("action", 0.1 * torch.ones(1, 2))["move"]  # an output error
        assert command.abs().max() < 1e-4, norm
    assert transform.obs_x_std.item() == 1.0
