import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
from tensorboard.backend.event_processing.event_accumulator import EventAccumulator

from arm7.compare import compare, paired_metrics
from arm7.efficiency import MotionCosts, motion_flags
from arm7.env import HOME, ReachEnv
from arm7.hybrid import HybridPolicy, load_hybrid
from arm7.recovery import Recovery
from arm7.rollout import CollectStats
from arm7.train_ppo import main


def angle(env, joint, target):
    lo, hi = env.arm.limits[joint - 1]
    return joint, np.array([2 * (target - lo) / (hi - lo) - 1], np.float32)


def test_motion_flags_and_terminal_adjustment():
    assert motion_flags(None, 1, .5) == (True, False)
    assert motion_flags((2, -8.), 1, .2) == (True, False)
    assert motion_flags((2, -8.), 2, 1.) == (False, True)
    assert motion_flags((2, -8.), 2, -.1) == (True, False)
    c = MotionCosts()
    costs = [c.penalty(.3, .01, True, True, success, False, .03) for success in [False, True]]
    assert costs[0] - costs[1] == pytest.approx(c.micro + c.reversal)
    assert c.penalty(.3, .01, False, False, True, False, .03) == pytest.approx(costs[1])


def test_shared_transition_and_reset():
    c = MotionCosts()
    base = CollectStats(hybrid=True)
    efficient = CollectStats(hybrid=True, costs=c)
    scene = dict(goal=[.6, .45, .55], obstacle=[-.6, -.5, .3])
    for env in (base, efficient):
        env.reset(options=scene)
    for target in (10., 9.5):
        command = angle(base, 1, target)
        a, r0, *_ = base.step(command)
        b, r1, *_ = efficient.step(command)
        np.testing.assert_array_equal(a, b)
        assert r0 > r1
    assert efficient.rotation == pytest.approx(10.5, abs=1e-4)
    assert efficient.micro == efficient.reversals == 1
    assert efficient.base_return == pytest.approx(base.total)
    expected = (2 * c.command + c.per_degree * efficient.rotation +
                c.per_second * efficient.arm.data.time + c.micro + c.reversal)
    assert base.total - efficient.total == pytest.approx(expected)
    efficient.reset(options=scene)
    assert efficient.previous is None
    assert efficient.rotation == efficient.micro == efficient.reversals == 0


def test_collision_charges_executed_motion_only():
    c = MotionCosts()
    env = CollectStats(hybrid=True, costs=c)
    env.reset(options=dict(angles=np.zeros_like(HOME), goal=[.7, .2, .6],
                           obstacle=[.5, .5, .3]))
    _, reward, done, timeout, stats = env.step(angle(env, 1, 90.))
    assert done and not timeout and stats["collision"] == 1.
    assert 0 < stats["rotation_deg"] < 45.
    assert stats["rotation_deg"] == pytest.approx(env.arm.degrees[0])
    assert stats["base_return"] - reward > c.collision
    assert stats["time_s"] == env.arm.data.time


def test_paired_statistics_on_shared_successes():
    def row(ok, n):
        return dict(success=ok, steps=n, distance=.02, time_s=1., rotation_deg=90.,
                    micro_steps=0, reversals=0)

    m = paired_metrics([row(True, 4), row(True, 9), row(False, 4)],
                       [row(True, 2), row(False, 13), row(True, 5)],
                       names=("hybrid", "efficient"))
    assert m["both_succeeded"] == m["efficient_only"] == m["hybrid_only"] == 1
    assert m["efficient"]["steps"] == 2
    assert m["hybrid"]["steps"] == 4


def test_recovery_projects_goal_and_checks_without_moving():
    env = ReachEnv(hybrid=True)
    env.arm.reset(HOME)
    env.arm.execute([(2, 48.75)])
    env.reset(options=dict(goal=env.arm.tcp, obstacle=[-.5, -.5, .4]))
    recovery = Recovery()
    action, count = recovery.propose(env)
    assert count == 0
    assert env.command(action) == pytest.approx((2, 48.75), abs=1e-5)
    np.testing.assert_allclose(env.arm.degrees, HOME)
    assert env.step(action)[4]["is_success"]


def test_recovery_budget_reset_and_guard(env_seed=42):
    env = ReachEnv(hybrid=True)
    model, _ = load_hybrid(env, "examples/hybrid/policy.pt")
    p = HybridPolicy(env, model.model, recover=True)
    env.reset(seed=env_seed)
    rng = np.random.default_rng(0)
    for k in range(4):
        env.steps = k
        assert p.recovery.stalled(env) == (k == 3)
    p.recovery.used = 1
    env.reset(seed=env_seed)
    assert not p.recovery.stalled(env)
    assert p.recovery.used == 0
    calls = []
    env.arm.can_execute = lambda *cmd: calls.append(cmd) or False
    action, _, count = p.choose(rng, guard=True)
    assert action is None and count == len(calls) <= 42
    action, _, count = p.choose(rng, guard=False)
    assert action is not None and count == 0


def test_finetune_end_to_end():
    with TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp) / "tuned"
        args = ["--device", "cpu", "--output", str(out), "--updates", "1",
                "--rollout", "64", "--envs", "1", "--epochs", "1", "--efficiency",
                "--init", "examples/hybrid/policy.pt"]
        with pytest.raises(ValueError, match="action space"):
            main(args)
        main(args + ["--hybrid"])
        assert json.loads((out / "config.json").read_text())["motion_costs"]["micro"] > 0
        tb = EventAccumulator(str(out / "tb")).Reload()
        assert tb.Scalars("episode/reversals") and tb.Scalars("episode/micro_steps")
        result = compare("examples/ppo/policy.pt", "examples/policy.json", 95, 2,
                         out / "eval", efficient=out / "policy.pt",
                         control="examples/hybrid/policy.pt")
        assert result["efficient_guarded"]["collisions"] == 0
        assert result["recovery_guarded"]["collisions"] == 0
        assert "paired_control_guarded" in result
        assert "paired_efficient_raw" in result
