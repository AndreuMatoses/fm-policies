import pytest
import torch

from fm_policies.checkpoint import load_policy, save_policy_config
from fm_policies.data.chunks import ChunkDataset, ChunkTransform, load_episodes, save_episodes
from fm_policies.data.rotations import quat_to_6d, sixd_to_quat
from fm_policies.data.toy import make_trajectories, point_robot_episodes
from fm_policies.models import ChunkDiT
from fm_policies.policies import EnsemblePolicy, RecedingPolicy, RTCPolicy, soft_mask
from fm_policies.trainers import FlowTrainer


def robot_episodes(n=4, T=12):
    """Random episodes with a quaternion, a normalized field and a raw field."""
    quat = torch.nn.functional.normalize(torch.randn(n, T, 4), dim=-1)
    return [
        {"obs": {"tcp_pos": torch.randn(T, 3) * 5 + 1, "tcp_quat": quat[i], "phase": torch.ones(T, 1)},
         "action": {"target_pos": torch.randn(T, 3) * 2, "target_quat": quat[i], "gripper": torch.rand(T, 1)},
         "label": i % 2}
        for i in range(n)
    ]  # fmt: skip


def test_rotation_round_trip():
    quat = torch.nn.functional.normalize(torch.randn(32, 4), dim=-1)
    back = sixd_to_quat(quat_to_6d(quat))
    assert torch.allclose(back * torch.sign((back * quat).sum(-1, keepdim=True)), quat, atol=1e-5)


def test_transform_round_trip_and_manifest():
    episodes = robot_episodes()
    data = ChunkDataset(episodes, T_chunk=4, n_obs_steps=2, raw_fields=("phase", "gripper"))
    tf = data.transform
    assert (tf.d_obs, tf.d_action, tf.obs_dim) == (3 + 6 + 1, 3 + 6 + 1, 20)
    assert tf.obs_slices == [("tcp_pos", 0, 3), ("tcp_quat", 3, 9), ("phase", 9, 10)]

    action = episodes[0]["action"]
    decoded = tf.denormalize_action(tf.encode("action", action))
    assert torch.allclose(decoded["target_pos"], action["target_pos"], atol=1e-5)
    assert torch.allclose(decoded["gripper"], action["gripper"])
    assert torch.allclose(decoded["target_quat"].abs(), action["target_quat"].abs(), atol=1e-5)

    tf2 = ChunkTransform.from_manifest(tf.to_manifest())
    assert torch.allclose(tf2.normalize_obs(episodes[1]["obs"]), tf.normalize_obs(episodes[1]["obs"]))


def test_chunk_dataset_and_h5(tmp_path):
    episodes = robot_episodes(n=10)
    save_episodes(tmp_path / "demo.h5", episodes, meta={"control_dt": 0.05})
    loaded, meta = load_episodes(tmp_path / "demo.h5")
    assert meta == {"control_dt": 0.05} and len(loaded) == 10
    data = ChunkDataset.from_h5(tmp_path / "demo.h5", T_chunk=4, n_obs_steps=2, val_fraction=0.2, return_mask=True)
    batch, val = data.sample(6), data.sample_val(3)
    assert batch["x1"].shape == (6, 4, 10) and batch["obs"].shape == (6, 20) and batch["mask"].shape == (6, 4, 1)
    assert val["x1"].shape == (3, 4, 10) and data.num_classes == 2 and data.transform.meta["control_dt"] == 0.05


def test_soft_mask():
    weight = soft_mask(T_chunk=10, n_action_exec=4, inference_delay=2)
    assert (weight[:2] == 1).all() and (weight[6:] == 0).all() and (weight[2:6].diff() < 0).all()
    exp = soft_mask(10, 4, 2, decay="exp")[2:6]
    assert ((exp > 0) & (exp < 1)).all()


@pytest.mark.parametrize("policy_cls, kwargs", [
    (RecedingPolicy, {"n_action_exec": 3}),
    (RecedingPolicy, {"n_action_exec": 3, "simulator": "sde", "guidance_scale": 2.0}),
    (RTCPolicy, {"n_action_exec": 3, "inference_delay": 1}),
    (EnsemblePolicy, {}),
])  # fmt: skip
def test_policies_closed_loop(policy_cls, kwargs):
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8, n_obs_steps=2)
    tf = data.transform
    net = ChunkDiT(T_chunk=8, d_action=tf.d_action, dim=32, depth=1, heads=2, num_classes=1, obs_dim=tf.obs_dim).eval()
    policy = policy_cls(net, tf, batch_size=3, num_steps=3, y=0, **kwargs)
    state, goal = torch.zeros(3, 2), torch.ones(3, 2)
    for _ in range(7):
        state = policy.step({"state": state, "goal": goal})["next_state"]
        assert state.shape == (3, 2) and state.isfinite().all()
    assert policy.plan()["next_state"].shape == (3, 8, 2)


def test_noise_control_and_rtc_agreement():
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8)
    tf = data.transform
    net = ChunkDiT(T_chunk=8, d_action=tf.d_action, dim=32, depth=1, heads=2, obs_dim=tf.obs_dim).eval()
    obs = {"state": torch.zeros(1, 2), "goal": torch.ones(1, 2)}

    # The same noise gives the same chunk.
    policy = RecedingPolicy(net, tf, n_action_exec=4)
    x0 = policy.new_noise()
    first = policy.set_next_x0(x0).step(obs)["next_state"]
    assert torch.equal(policy.last_x0, x0)
    assert torch.allclose(policy.reset().set_next_x0(x0).step(obs)["next_state"], first)

    # With weight 1, the new RTC chunk starts where the previous chunk continues.
    policy = RTCPolicy(net, tf, n_action_exec=4, inference_delay=2, num_steps=20)
    for _ in range(4):
        policy.step(obs)
    previous = policy._chunk.clone()
    policy.step(obs)
    assert torch.allclose(policy._chunk[:, :2], previous[:, 4:6], atol=1e-3)


def test_save_and_load_policy(tmp_path):
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8)
    model_kwargs = dict(T_chunk=8, d_action=2, dim=32, depth=1, heads=2, num_classes=1, obs_dim=data.transform.obs_dim)
    trainer = FlowTrainer(data)
    trainer.train(ChunkDiT(**model_kwargs), num_steps=2, batch_size=4, output_dir=str(tmp_path))
    save_policy_config(trainer.output_dir, model_kwargs, data.transform)
    net, tf = load_policy(trainer.output_dir)
    action = RecedingPolicy(net, tf).step({"state": torch.zeros(2), "goal": torch.ones(2)})
    assert action["next_state"].shape == (1, 2)


RELATIVE = dict(relative_actions={"target_pos": "tcp_pos", "target_quat": "tcp_quat"}, relative_frame="tcp_quat")


def same_rotation(a, b, atol=1e-4):
    return torch.allclose((a * b).sum(-1).abs(), torch.ones(a.shape[:-1]), atol=atol)


def test_relative_round_trip():
    episodes = robot_episodes()
    tf = ChunkDataset(episodes, T_chunk=4, **RELATIVE).transform
    action = {name: torch.as_tensor(value)[None, :4] for name, value in episodes[0]["action"].items()}  # 1 T d
    obs = {name: torch.as_tensor(value)[:1] for name, value in episodes[0]["obs"].items()}  # 1 d
    relative = tf.to_relative(action, obs)
    assert not torch.allclose(relative["target_pos"], action["target_pos"])
    assert torch.equal(relative["gripper"], action["gripper"])  # not in `relative_actions`
    back = tf.to_absolute(relative, obs)
    assert torch.allclose(back["target_pos"], action["target_pos"], atol=1e-5)
    assert same_rotation(back["target_quat"], action["target_quat"])
    # A chunk relative to one pose, expressed relative to the same pose, does not change.
    chunk = tf.encode("action", relative)
    assert torch.allclose(tf.rebase(chunk, obs, obs), chunk, atol=1e-4)
    assert ChunkTransform.from_manifest(tf.to_manifest()).relative == tf.relative


def test_relative_dataset_matches_absolute():
    episodes = robot_episodes(n=6)
    absolute = ChunkDataset(episodes, T_chunk=4, n_obs_steps=2)
    relative = ChunkDataset(episodes, T_chunk=4, n_obs_steps=2, **RELATIVE)
    torch.manual_seed(0)
    batch_abs = absolute.sample(8)
    torch.manual_seed(0)
    batch_rel = relative.sample(8)
    # The relative chunk and the observation at its start give the absolute chunk again.
    tf = relative.transform
    start_obs = tf.decode("obs", batch_rel["obs"].view(8, 2, -1)[:, -1])
    restored = tf.to_absolute(tf.decode("action", batch_rel["x1"]), start_obs)
    expected = absolute.transform.decode("action", batch_abs["x1"])
    assert torch.allclose(restored["target_pos"], expected["target_pos"], atol=1e-4)
    assert same_rotation(restored["target_quat"], expected["target_quat"])
    # Relative positions are small and centered, so their statistics differ from the absolute ones.
    assert tf.action_target_pos_std.mean() != absolute.transform.action_target_pos_std.mean()


@pytest.mark.parametrize("policy_cls", [RecedingPolicy, RTCPolicy])
def test_relative_policy_returns_absolute_actions(policy_cls):
    data = ChunkDataset(robot_episodes(), T_chunk=8, n_obs_steps=2, raw_fields=("phase",), **RELATIVE)
    tf = data.transform
    net = ChunkDiT(**tf.model_kwargs(), dim=32, depth=1, heads=2).eval()
    for p in net.out_proj.parameters():
        torch.nn.init.zeros_(p)  # the model output is zero, so each chunk is the mean relative action
    policy = policy_cls(net, tf, batch_size=2, n_action_exec=3, num_steps=4)
    quat = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1)
    obs = {"tcp_pos": torch.tensor([[5.0, 5.0, 5.0], [-3.0, 0.0, 2.0]]), "tcp_quat": quat, "phase": torch.ones(2, 1)}
    moved = {**obs, "tcp_pos": obs["tcp_pos"] + 1.0}

    # The model output is zero, so the chunk is equal to its noise x0: a known relative action.
    x0 = policy.new_noise()
    first = policy.set_next_x0(x0).step(obs)
    expected = tf.to_absolute(tf.decode("action", x0[:, 0]), obs)
    assert torch.allclose(first["target_pos"], expected["target_pos"], atol=1e-4)
    assert same_rotation(first["target_quat"], expected["target_quat"])
    # In the same chunk, the reference stays the pose at the start of the chunk.
    second = tf.to_absolute(tf.decode("action", x0[:, 1]), obs)
    assert torch.allclose(policy.step(moved)["target_pos"], second["target_pos"], atol=1e-4)
    for _ in range(5):  # the next chunks run too (RTC expresses the old chunk relative to the new pose)
        assert policy.step(moved)["target_pos"].isfinite().all()
    with pytest.raises(AssertionError):
        EnsemblePolicy(net, tf)


## Regression tests for the findings of the code review


def relative_policy(policy_cls, **kwargs):
    data = ChunkDataset(robot_episodes(), T_chunk=8, n_obs_steps=2, raw_fields=("phase", "gripper"), **RELATIVE)
    net = ChunkDiT(**data.transform.model_kwargs(), dim=32, depth=1, heads=2).eval()
    quat = torch.nn.functional.normalize(torch.randn(2, 4), dim=-1)
    obs = {"tcp_pos": torch.randn(2, 3), "tcp_quat": quat, "phase": torch.ones(2, 1)}
    return policy_cls(net, data.transform, batch_size=2, n_action_exec=3, **kwargs), obs


def test_reference_does_not_follow_the_observation_buffer():
    policy, obs = relative_policy(RecedingPolicy, num_steps=3)
    policy.step(obs)
    plan = policy.plan()["target_pos"].clone()
    obs["tcp_pos"] += 10.0  # an environment that writes its new state into the same tensor
    assert torch.allclose(policy.plan()["target_pos"], plan)


def test_returned_action_is_not_a_view_of_the_chunk():
    policy, obs = relative_policy(RecedingPolicy, num_steps=3)
    chunk = policy.step(obs) and policy._chunk.clone()
    policy.plan()["gripper"].zero_()  # a raw field, changed in place by the caller
    assert torch.equal(policy._chunk, chunk)


def test_rtc_with_sde_keeps_the_frozen_actions():
    policy, obs = relative_policy(RTCPolicy, num_steps=5, inference_delay=2, simulator="sde")
    for _ in range(3):
        policy.step(obs)
    previous = policy.plan()["target_pos"].clone()
    policy.step(obs)  # replan: the first 2 actions are the actions 3 and 4 of the previous chunk
    assert torch.allclose(policy.plan()["target_pos"][:, :2], previous[:, 3:5], atol=1e-4)


def test_policy_does_not_move_the_transform_of_the_dataset():
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8)
    net = ChunkDiT(**data.transform.model_kwargs(), dim=32, depth=1, heads=2).eval()
    assert RecedingPolicy(net, data.transform).transform is not data.transform


def test_constant_signal_is_only_centered():
    episodes = robot_episodes()
    for episode in episodes:
        episode["obs"]["goal_height"] = torch.full((12, 1), 0.02)
    tf = ChunkDataset(episodes, T_chunk=4).transform
    assert tf.obs_goal_height_std == 1.0
    noisy = {**episodes[0]["obs"], "goal_height": torch.full((12, 1), 0.021)}
    assert tf.normalize_obs(noisy).abs().max() < 20  # a division by a tiny std would give 1000


def test_guidance_training_without_class_labels(tmp_path):
    data = ChunkDataset(point_robot_episodes([make_trajectories("sin", 4, 20)]), T_chunk=8)  # the batch has "y"
    net = ChunkDiT(**data.transform.model_kwargs(), dim=32, depth=1, heads=2)  # no `num_classes`
    FlowTrainer(data, p_uncond=0.5).train(net, num_steps=2, batch_size=8, output_dir=str(tmp_path))


def test_attributes_several_labels_for_each_sample(tmp_path):
    episodes = point_robot_episodes([make_trajectories("sin", 6, 20)])
    for i, episode in enumerate(episodes):
        episode["label"] = [i % 2, i % 3]  # two attributes, with 2 and 3 labels
    save_episodes(str(tmp_path / "e.h5"), episodes)
    assert load_episodes(str(tmp_path / "e.h5"))[0][3]["label"] == [1, 0]
    data = ChunkDataset(episodes, T_chunk=8)
    assert data.num_classes == (2, 3) and data.sample(5)["y"].shape == (5, 2)
    net = ChunkDiT(**data.transform.model_kwargs(), dim=32, depth=1, heads=2, num_classes=data.num_classes)
    assert net.null_label == (2, 3)
    batch = data.sample(4)
    xt, t = torch.randn_like(batch["x1"]), torch.rand(4)
    null = torch.tensor([[2, 3]]).expand(4, -1)

    def tokens(y):
        return net.conditioner.tokens([t], y, batch["obs"])

    with torch.no_grad():
        net(xt, t, y=null, obs=batch["obs"])
        # one token for each attribute, after the observation tokens
        assert (
            tokens(null).shape[1] == tokens(None).shape[1] == net.conditioner.obs_tokenizer(batch["obs"]).shape[1] + 2
        )
        # no label is the null label of each attribute; a given label changes its token only
        assert torch.equal(tokens(None), tokens(null))
        changed = (tokens(torch.tensor([[0, 3]] * 4)) != tokens(null)).any(-1)[0]
        assert changed.tolist() == [False] * (len(changed) - 2) + [True, False]
    # the training drops each attribute alone, and all of them
    trainer = FlowTrainer(data, p_uncond=0.3, p_attr_drop=0.5)
    trainer.model = net
    torch.manual_seed(0)
    y = trainer.drop_conditioning({**data.sample(400)})["y"]
    given = y != torch.tensor([2, 3])
    assert 0.25 < given.float().mean() < 0.45  # (1 - 0.3) * (1 - 0.5) = 0.35
    assert (given[:, 0] != given[:, 1]).any()  # one attribute given, the other one not
    trainer.train(net, num_steps=2, batch_size=8, output_dir=str(tmp_path))
    # a policy gets the labels of all attributes, with guidance
    policy = RecedingPolicy(net, data.transform, batch_size=3, n_action_exec=4, guidance_scale=2.0, y=[1, 3])
    assert policy.y.shape == (3, 2)
    obs = {name: torch.as_tensor(values[:1]).expand(3, -1) for name, values in episodes[0]["obs"].items()}
    assert all(torch.isfinite(value).all() for value in policy.step(obs).values())
    # composed guidance: with one given attribute and scale 1 it is the conditional field
    from fm_policies.simulators import VectorFieldODE

    one = torch.tensor([[1, 3]] * 4)
    plain, composed = VectorFieldODE(net), VectorFieldODE(net, compose=True)
    with torch.no_grad():
        assert torch.allclose(plain.drift_coefficient(xt, t, y=one, obs=batch["obs"]),
                              composed.drift_coefficient(xt, t, y=one, obs=batch["obs"]), atol=1e-5)  # fmt: skip
        both = composed.drift_coefficient(xt, t, y=torch.tensor([[1, 0]] * 4), obs=batch["obs"])
    assert both.shape == xt.shape and torch.isfinite(both).all()
    composed_policy = RecedingPolicy(net, data.transform, batch_size=3, n_action_exec=4, y=[1, 0], compose=True)
    assert all(torch.isfinite(value).all() for value in composed_policy.step(obs).values())


def test_episode_weights_change_the_sampling():
    episodes = point_robot_episodes([make_trajectories("sin", 4, 20)])
    for i, episode in enumerate(episodes):
        episode["label"], episode["weight"] = i, (9.0 if i == 2 else 1.0)
    data = ChunkDataset(episodes, T_chunk=8)
    torch.manual_seed(0)
    share = (data.sample(3000)["y"] == 2).float().mean()
    assert 0.7 < share < 0.8  # 9 of 12
