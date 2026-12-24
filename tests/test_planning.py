import json

import numpy as np
import pytest
import torch

from arm7.beam import AdaptivePolicy, BeamPolicy
from arm7.diagnose import COHORT, diagnose
from arm7.distill import objective, replay
from arm7.plan_eval import PHASE9
from arm7.policy import episode
from arm7.ppo import open_policy
from arm7.verify_paths import verify


@pytest.fixture
def setup():
    torch.set_num_threads(1)
    env, policy, tau = open_policy(PHASE9)
    env.set_level(4)
    env.reset(seed=9800140)
    return env, policy, tau


def test_planner_does_not_mutate_live_state_or_call_viewer(setup):
    env, base, _ = setup
    env.on_frame = lambda *_: pytest.fail("Rendered a hypothetical motion")
    arm = env.arm
    obs = env._obs().copy()
    plan = BeamPolicy(env, base.model)
    path, _ = plan.plan()
    assert 1 <= len(path) <= 3
    assert env.steps == 0 and arm.data.time == 0
    np.testing.assert_array_equal(obs, env._obs())
    assert arm.can_execute(*env.command(path[0]))
    with pytest.raises(ValueError):
        plan.choose(None, guard=False)


@pytest.mark.parametrize("depth", [1, 3, 5])
def test_depth_limit_and_final_budget(setup, depth):
    env, base, _ = setup
    env.steps = env.horizon-1
    plan = BeamPolicy(env, base.model, depth)
    commands, _ = plan.plan()
    assert len(commands) == 1 and plan.expanded <= 8


def test_success_path_and_teacher_replay(setup):
    env, base, tau = setup
    plan = BeamPolicy(env, base.model)
    seed = 9800140
    row, _ = episode(env, plan, seed, np.random.default_rng(seed), tau, guard=True)
    assert row["success"] and not row["collision"]
    ds = verify(env, row, row["commands"])
    assert ds[1] > ds[0] and ds[-1] <= env.tolerance
    samples = replay(env, row)
    assert len(samples) == len(row["commands"])
    x, j, y = zip(*samples)
    batch = (torch.tensor(np.stack(x)), torch.tensor(j), torch.tensor(y))
    with torch.no_grad():
        ref = base.model(batch[0])
    loss, stats = objective(base.model, batch, ref)
    assert torch.isfinite(stats).all()
    loss.backward()
    assert base.model.mean_head.weight.grad.abs().sum() > 0
    assert base.model.joint_head.weight.grad.abs().sum() > 0
    with pytest.raises(ValueError):
        replay(env, dict(row, commands=row["commands"][:-1]))


def test_adaptive_switch_and_reset(setup):
    env, base, tau = setup
    plan = AdaptivePolicy(env, base.model)
    env.steps = 10
    rng = np.random.default_rng(0)
    action, _, _ = plan.choose(rng, temperature=tau)
    assert action and plan.switched_at == 10
    assert env.arm.can_execute(*env.command(action))
    env.reset(seed=7)
    plan.choose(rng, temperature=tau)
    assert plan.switched_at in (None, 0)


def test_replay_failure_diagnostics(setup):
    env, _, _ = setup
    rows = list(map(json.loads, COHORT.read_text().splitlines()))
    assert len(rows) == 56
    for row in rows:
        assert diagnose(env, dict(row, collision=bool(row["contact"]),
                                  distance=row["distances_m"][-1]))["cause"] == row["cause"]
