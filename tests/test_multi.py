from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from arm7.attention import AttentionActorCritic
from arm7.controller import Collision
from arm7.env import HOME, ReachEnv
from arm7.eval_multi import benchmark
from arm7.ppo import open_policy
from arm7.scene import KINDS, OBS_DIM
from arm7.train_ppo import curriculum, main


@pytest.fixture
def env():
    torch.set_num_threads(1)
    return ReachEnv(multi=True, hybrid=True)


def test_seeded_valid_levels_and_masks(env):
    check_env(env, skip_render_check=True)
    for level in range(1, 5):
        env.set_level(level)
        counts, shapes = set(), set()
        for seed in range(25):
            obs, _ = env.reset(seed=seed)
            assert obs.shape == (OBS_DIM,) and env.arm.data.ncon == 0
            assert env.distance >= .32
            n = len(env.scene.objects)
            counts.add(n)
            shapes.update(obj["kind"] for obj in env.scene.objects)
            assert env.scene.tokens[:, -1].sum() == n
            assert not env.scene.tokens[n:].any()
            assert np.allclose(env.arm.degrees, HOME) == (level == 1)
            np.testing.assert_array_equal(env.reset(seed=seed)[0], obs)
        assert counts == ({4} if level == 4 else set(range(1, level + 1)))
        assert shapes == ({"sphere"} if level == 1 else set(KINDS))


@pytest.mark.parametrize("shape", KINDS)
def test_shape_size_and_arc_contact_in_last_slot(env, shape):
    def scene(size, center):
        return dict(angles=[0] * 7, goal=[.7, .3, .3],
                    obstacles=[dict(kind="sphere", center=[-.6, y, .2], size=[.03])
                               for y in (-.25, 0, .25)] +
                              [dict(kind=shape, center=center,
                                    size=[size] * {"sphere":1, "cylinder":2, "box":3}[shape])])

    env.reset(options=scene(.02, [.5, .09, .3]))
    with pytest.raises(Collision):
        env.reset(options=scene(.1, [.5, .09, .3]))
    env.reset(options=scene(.02, [.5, .09, .3]))
    env.reset(options=scene(.08, [.5, .5, .3]))
    assert not env.arm.can_execute(1, 90.)
    assert env.arm.data.time == 0
    with pytest.raises(Collision):
        env.arm.execute([(1, 90.), (2, 10.)])
    assert 0 < env.arm.degrees[0] < 45
    assert not env.arm.degrees[1:].any()


def test_custom_scene_bounds_and_reset(env):
    base = dict(goal=[.6, .3, .5], angles=HOME)
    obj = dict(kind="box", center=[-.5, 0., .4], size=[.05, .04, .08])
    for invalid in ([], [obj]*5, [dict(obj, size=[1., 1., 1.])],
                    [dict(obj, size=[np.nan, 0., 0.])], [dict(obj, kind="unknown")]):
        with pytest.raises(ValueError):
            env.reset(options=dict(base, obstacles=invalid))
    env.set_level(4)
    env.reset(seed=133)
    env.reset(options=dict(base, obstacles=[obj]))
    assert (env.arm.data.mocap_pos[:, 2] > 0).sum() == 2  # goal and one visible object


def test_attention_mask_permutation_gradient_and_transfer(env):
    _, parent, _ = open_policy("examples/phase51/policy.pt")
    model = AttentionActorCritic(env.arm.limits)
    model.transfer(parent.model)
    torch.testing.assert_close(model.trunk[0].weight[:, :16], parent.model.trunk[0].weight)
    obs = torch.from_numpy(env.reset(seed=8)[0])
    table = obs[13:].view(4, 10)
    assert 1 < int(table[:, 9].sum()) < 4
    _, w = model.encode(obs)
    assert w[table[:, 9] == 0].sum() == 0
    assert w.sum().item() == pytest.approx(1.)
    swapped = torch.cat([obs[:13], table.flip(0).flatten()])
    swapped[13:22] = 123.  # masked slot
    for a, b in zip(model(obs), model(swapped)):
        torch.testing.assert_close(a, b, rtol=1e-4, atol=1e-5)
    model.value(obs).backward()
    assert model.key.weight.grad.abs().sum() > 0
    assert model.query.weight.grad.abs().sum() > 0


def test_curriculum_checkpoint_and_eval():
    assert [curriculum(i, 500) for i in (1, 50, 51, 200, 201, 500)] == [1, 1, 2, 2, 3, 3]
    with TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp) / "small"
        main(["--multi", "--efficiency", "--init", "examples/phase51/policy.pt",
              "--updates", "3", "--device", "cpu", "--rollout", "36", "--epochs", "1",
              "--envs", "2", "--output", str(out)])
        env, policy, _ = open_policy(out / "policy.pt")
        assert isinstance(policy.model, AttentionActorCritic)
        assert env.observation_space.shape == (OBS_DIM,)
        report = benchmark(out / "policy.pt", "examples/phase51/policy.pt", out / "eval", 11, 1)
        assert len(report["levels"]) == 4
        assert report["levels"]["4"]["attention_guard"]["collisions"] == 0
        assert report["levels"]["4"]["attention_guard"]["by_count"]["4"]["episodes"] == 1
