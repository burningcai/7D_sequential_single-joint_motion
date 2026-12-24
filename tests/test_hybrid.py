from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env
from torch.distributions import Categorical, Normal

from arm7.compare import compare
from arm7.env import HOME, ReachEnv
from arm7.hybrid import HybridActorCritic, HybridPolicy
from arm7.ppo import open_policy, save_checkpoint, update
from arm7.rollout import collect, make_vector
from arm7.train_ppo import parse_args


@pytest.fixture
def env():
    torch.set_num_threads(1)
    torch.manual_seed(42)
    e = ReachEnv(hybrid=True)
    e.reset(seed=42)
    return e


def test_continuous_command_and_holds(env):
    check_env(env, skip_render_check=True)
    env.reset(options=dict(goal=[.6, -.3, .65], obstacle=[-.5, -.5, .4]))
    before = env.arm.degrees
    samples = []

    def frame(j, data):
        assert j == 2
        assert np.flatnonzero(data.qvel).tolist() == [1]
        np.testing.assert_array_equal(np.delete(env.arm.degrees, 1), np.delete(before, 1))
        samples.append(data.qpos[1])

    env.on_frame = frame
    lo, hi = env.arm.limits[1]
    normalized = 2 * (47.36 - lo) / (hi - lo) - 1
    _, _, _, _, info = env.step((2, np.array([normalized], np.float32)))
    assert len(samples) > 1 and np.all(np.diff(samples) > 0)
    assert info["command"] == pytest.approx((2, 47.36), abs=1e-5)
    assert env.arm.degrees[1] == pytest.approx(47.36, abs=1e-5)


def test_bounds_and_invalid_actions(env):
    for j in range(1, 8):
        for i, u in enumerate([-1., 1.]):
            _, angle = env.command((j, np.array([u], np.float32)))
            assert angle == pytest.approx(env.arm.limits[j-1, i])
            env.arm._validate(j, angle)
    for j, u in [(0, 0.), (8, 0.), (1, np.nan), (2, 1.1)]:
        with pytest.raises(ValueError):
            env.step((j, np.array([u], np.float32)))
    np.testing.assert_allclose(env.arm.degrees, HOME)


def test_joint_density_and_unselected_gradients(env):
    model = HybridActorCritic(env.arm.limits)
    obs = torch.from_numpy(env._obs()).repeat(64, 1)
    with torch.no_grad():
        actions, old, _, (joint, encoded) = model.sample(obs)
    logp, ent, _ = model.evaluate_actions(obs, actions)
    torch.testing.assert_close(logp, old, rtol=1e-5, atol=1e-5)
    logits, mean, scale, _ = model(obs)
    j = actions[:, 0].long()
    idx = torch.arange(len(j))
    expected = Categorical(logits=logits).log_prob(j) + Normal(
        mean[idx, j], scale[idx, j].exp()).log_prob(actions[:, 1])
    torch.testing.assert_close(logp, expected)
    assert ent.isfinite().all()
    assert np.all((joint >= 1) & (joint <= 7))
    assert np.max(np.abs(encoded)) <= 1 and len(np.unique(encoded)) > 42
    logp[0].backward()
    for head in (model.mean_head, model.scale_head):
        assert torch.nonzero(head.bias.grad).flatten().tolist() == [j[0].item()]


def test_guard_has_bounded_retries_and_no_motion(env, monkeypatch):
    policy = HybridPolicy(env, HybridActorCritic(env.arm.limits))
    original = env.arm.degrees.copy()
    monkeypatch.setattr(env.arm, "can_execute", lambda j, q: False)
    for temp, expected in [(0., 7), (.35, 42)]:
        action, _, rejected = policy.choose(np.random.default_rng(0), temperature=temp, guard=True)
        assert action is None and rejected == expected
    np.testing.assert_array_equal(env.arm.degrees, original)


def test_hybrid_rollout_checkpoint_and_comparison(env):
    args = parse_args(["--hybrid", "--envs", "2", "--rollout", "36", "--epochs", "1"])
    model = HybridActorCritic(env.arm.limits)
    vector = make_vector(2, hybrid=True)
    try:
        obs, _ = vector.reset(seed=4)
        _, batch, stats = collect(vector, obs, model, args)
    finally:
        vector.close()
    assert stats["episodes"] >= 2
    assert batch[1].shape == (72, 2)
    before = model.mean_head.weight.detach().clone()
    losses = update(model, torch.optim.Adam(model.parameters()), batch, args)
    assert np.isfinite(list(losses.values())).all()
    assert not torch.equal(before, model.mean_head.weight)
    with TemporaryDirectory(dir=".") as folder:
        path = Path(folder) / "test.pt"
        save_checkpoint(path, model, 72, 4, .35)
        e, policy, temp = open_policy(path)
        assert e.hybrid and temp == .35
        for a, b in zip(model(batch[0]), policy.model(batch[0])):
            torch.testing.assert_close(a, b)
        report = compare("examples/ppo/policy.pt", "examples/policy.json",
                         2000000, 3, Path(folder), hybrid=path)
        assert report["hybrid_guarded"]["collisions"] == 0
        assert report["hybrid_raw"]["episodes"] == 3
