from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from arm7.compare import compare
from arm7.env import JOINTS, ReachEnv
from arm7.ppo import ActorCritic, advantages, load_ppo, save_checkpoint, update
from arm7.rollout import collect, make_vector
from arm7.train_ppo import main, parse_args


@pytest.fixture(scope="module", autouse=True)
def single_thread():
    before = torch.get_num_threads()
    torch.set_num_threads(1)
    yield
    torch.set_num_threads(before)


@pytest.fixture
def output():
    with TemporaryDirectory(dir=".") as path:
        yield Path(path)


def test_architecture_and_limit_mask():
    env = ReachEnv()
    obs, _ = env.reset(seed=7)
    model = ActorCritic(env.arm.limits)
    assert sum(p.numel() for p in model.parameters()) == 81195
    obs[:7] = env.arm.limits[:, 1] / 180
    logits, v = model(torch.from_numpy(obs).repeat(2, 1))
    assert logits.shape == (2, 42) and v.shape == (2,)
    assert torch.isneginf(logits.reshape(2, 7, 6)[:, :, 3:]).all()
    assert torch.isfinite(logits.reshape(2, 7, 6)[:, :, :3]).all()


def test_gae_stops_at_done_and_bootstraps_last_step():
    reward = torch.tensor([[1.], [2.], [3.]])
    value = torch.tensor([[.5], [.75], [1.]])
    done = torch.tensor([[False], [True], [False]])
    adv, returns = advantages(reward, value, done, torch.tensor([2.]), .9, 1.)
    torch.testing.assert_close(returns[:, 0], torch.tensor([2.8, 2., 4.8]))
    torch.testing.assert_close(adv, returns - value)


def test_timeout_bootstraps_terminal_observation():
    class FakeBatch:
        num_envs = 1

        def step(self, action):
            # The final obs has value 2, the auto-reset obs has value 5.
            return (np.full((1, 16), 5., np.float32), np.array([1.]),
                    np.array([False]), np.array([True]),
                    {"final_info": {}, "final_obs": [np.full(16, 2., np.float32)]})

    class ConstantActor:
        def value(self, x):
            return x[:, 0]

        def __call__(self, x):
            return torch.zeros((1, 42)), self.value(x)

    args = parse_args(["--rollout", "2", "--envs", "1"])
    _, batch, _ = collect(FakeBatch(), np.zeros((1, 16), np.float32), ConstantActor(), args)
    torch.testing.assert_close(batch[-1], torch.full((2,), 1 + args.gamma * 2))


def test_parallel_rollout_and_update(output):
    args = parse_args(["--envs", "2", "--rollout", "40", "--epochs", "2"])
    env = ReachEnv()
    model = ActorCritic(env.arm.limits)
    old = model.actor.weight.detach().clone()
    envs = make_vector(args.envs)
    try:
        obs, _ = envs.reset(seed=123)
        assert not np.array_equal(obs[0], obs[1])
        _, batch, stats = collect(envs, obs, model, args)
    finally:
        envs.close()
    assert stats["episodes"] >= 2
    assert batch[0].shape == (80, 16)
    assert torch.all((0 <= batch[1]) & (batch[1] < len(JOINTS)))
    losses = update(model, torch.optim.Adam(model.parameters()), batch, args)
    assert all(np.isfinite(v) for v in losses.values())
    assert not torch.equal(old, model.actor.weight)
    path = output / "test.pt"
    save_checkpoint(path, model, 80, 123, .7)
    policy, temp = load_ppo(env, path)
    assert temp == .7
    for a, b in zip(model(batch[0]), policy.model(batch[0])):
        torch.testing.assert_close(a, b)


def test_training_writes_tensorboard(output):
    run = output / "smoke"
    main(["--output", str(run), "--device", "cpu", "--envs", "1",
          "--rollout", "40", "--updates", "2", "--epochs", "1"])
    tb = EventAccumulator(str(run / "tb")).Reload()
    for tag in ("episode/success", "episode/collision", "episode/distance_m",
                "episode/rotation_deg", "episode/time_s", "ppo/actor_loss",
                "ppo/critic_loss", "ppo/entropy"):
        assert [e.step for e in tb.Scalars(tag)] == [40, 80]
    assert (run / "policy.pt").is_file()
    assert (run / "training.svg").read_text(encoding="utf-8").startswith("<svg")
    comparison = compare(run / "policy.pt", "examples/policy.json", 2000000, 3,
                         run / "eval")
    for name in ("ppo_guarded", "linear_guarded"):
        assert comparison[name]["collisions"] == 0
        assert comparison[name]["episodes"] == 3
    assert (run / "eval" / "episodes.csv").is_file()
