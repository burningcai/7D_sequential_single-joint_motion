from itertools import groupby

import numpy as np
import pytest
from gymnasium.utils.env_checker import check_env

from arm7.controller import Arm, Collision
from arm7.env import ReachEnv, HOME
from arm7.policy import Policy, episode, update_batch


def test_queue_and_exact_locks():
    arm = Arm()
    positions = [arm.degrees]
    order = []

    def inspect(joint, data):
        changed = np.flatnonzero(arm.degrees != positions[-1])
        assert changed.tolist() == [joint - 1]
        assert np.flatnonzero(data.qvel).tolist() == [joint - 1]
        assert np.max(abs(arm.degrees - positions[-1])) <= 1
        positions.append(arm.degrees)
        order.append(joint)

    arm.execute([(1, 90), (3, 10), (2, 100), (1, 15)], inspect)
    assert [j for j, _ in groupby(order)] == [1, 3, 2, 1]
    np.testing.assert_allclose(arm.degrees, [15, 100, 10, 0, 0, 0, 0])
    assert not arm.data.qvel.any()


@pytest.mark.parametrize("bad", [(0, 1), (8, 0), (2, 130), (1, np.nan), (2.5, 5)])
def test_invalid_commands_are_rejected_upfront(bad):
    arm = Arm()
    with pytest.raises(ValueError):
        arm.execute([(1, 10), bad])
    assert not arm.degrees.any()


def test_swept_collision_with_clear_endpoints():
    arm = Arm()
    obstacle = [.5, .5, .3]
    arm.reset([90, 0, 0, 0, 0, 0, 0], obstacle=obstacle)
    arm.reset(obstacle=obstacle)
    assert not arm.can_execute(1, 90)
    assert arm.can_execute(1, 10)
    assert not arm.degrees.any() and arm.data.time == 0
    with pytest.raises(Collision, match="ball"):
        arm.execute([(1, 90), (3, 10)])
    assert 0 < arm.degrees[0] < 45
    assert not arm.degrees[1:].any()
    assert arm.data.ncon == 0
    assert not arm.data.qvel.any()


def test_gym_and_seeded_reset():
    env = ReachEnv()
    check_env(env, skip_render_check=True)
    first, _ = env.reset(seed=37)
    second, _ = env.reset(seed=37)
    np.testing.assert_array_equal(first, second)
    assert np.allclose(env.arm.degrees, HOME)
    assert env.arm.data.ncon == 0


def test_discrete_command_success_and_timeout():
    env = ReachEnv(horizon=1)
    env.arm.reset(HOME)
    env.arm.execute([(1, 12)])
    options = dict(goal=env.arm.tcp, obstacle=[-.5, -.5, .4])
    env.reset(options=options)
    _, reward, done, timeout, info = env.step(4)
    assert done and not timeout and info["is_success"] and reward > 0
    assert info["command"] == (1, 12.)
    env.reset(options=options)
    _, _, done, timeout, _ = env.step(1)
    assert timeout and not done


def test_features_match_mujoco_and_learning():
    env = ReachEnv()
    env.reset(seed=43)
    p = Policy(env)
    x, valid = p.features()
    assert valid.all()
    for a in range(env.action_space.n):
        env.reset(seed=43)
        before = env.distance
        _, _, _, _, info = env.step(a)
        if not info["collision"]:
            assert x[a, 0] == pytest.approx((before - env.distance) / .12, abs=1e-10)
    rng = np.random.default_rng(13)
    batch = [episode(env, p, i, rng)[1] for i in range(8)]
    update_batch(p, batch, np.zeros((2, len(p.weights))), 1, .1)
    assert np.isfinite(p.weights).all() and p.weights.any()


def test_checkpoint_and_custom_goal():
    from arm7.train import load_policy

    env = ReachEnv()
    p = load_policy(env, "examples/policy.json")
    seed = 2000003
    result, _ = episode(env, p, seed, np.random.default_rng(seed), .35, guard=True)
    assert result["success"] and not result["collision"]
    env.arm.reset(HOME)
    options = dict(goal=env.arm.tcp, obstacle=[-.5, -.5, .4])
    result, _ = episode(env, p, seed, np.random.default_rng(seed), options=options)
    assert result["success"] and not result["commands"]
