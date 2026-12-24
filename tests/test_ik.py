import numpy as np
import pytest
import torch

from arm7.env import ReachEnv
from arm7.eval_ik import verify
from arm7.ik import TOLERANCE
from arm7.ik_ppo import IKActorCritic
from arm7.phase11 import Experiment
from arm7.rollout import IKEnv
from arm7.scene import make_arm, Scene
from arm7.train_ppo import parse_args


def test_probe_isolation_and_order():
    runner = Experiment(["multi"])
    arm = runner.env.arm
    runner.layout(11000000)
    initial = arm.degrees.copy()
    tcp = arm.tcp
    goal = runner.ik.solve(initial)
    assert goal is not None
    assert runner.ik.order(goal, fixed=True) is None
    assert runner.ik.order(goal, budget=6) is None
    path = runner.ik.order(goal)
    assert sorted(j for j, _ in path) == list(range(1, 8))
    assert arm.data.time == 0
    np.testing.assert_array_equal(arm.degrees, initial)
    np.testing.assert_array_equal(arm.tcp, tcp)
    for j, angle in path:
        assert arm.can_execute(j, angle)
        before = arm.degrees
        arm.execute([(j, angle)])
        np.testing.assert_array_equal(np.flatnonzero(arm.degrees != before), [j-1])
    assert np.linalg.norm(arm.tcp-arm.goal) <= TOLERANCE


def test_unreachable_and_budget():
    runner = Experiment(["multi"])
    scene = runner.layout(11000000)
    scene["goal"] = [3., 3., 3.]
    result = runner.run("multi", 17, scene)
    assert not result["success"] and result["steps"] == 0
    assert result["stage"] == "no_plan"
    assert runner.ik.plan(17, 0) == (None, None)


def test_observation_and_exact_action():
    env = IKEnv()
    assert ReachEnv().tolerance == .04 and env.tolerance == .001
    obs, _ = env.reset(seed=11000000)
    assert obs.shape == (170,) and env.observation_space.contains(obs)
    np.testing.assert_allclose(obs[149:156]*180, env.reference, atol=2e-5)
    np.testing.assert_allclose(obs[156:163]*180, env.reference-env.arm.degrees, atol=2e-5)
    model = IKActorCritic(env.arm.limits)
    for joint, target in env.ik.order(env.reference):
        u = model.bounded(torch.from_numpy(obs), torch.tensor(joint-1), torch.tensor(2.))
        action = (joint, u.numpy().reshape(1))
        assert env.command(action)[1] == pytest.approx(target, abs=5e-5)
        obs, _, done, timeout, info = env.step(action)
        assert obs[163+joint-1] == 1
    assert done and not timeout and info["success"]


@pytest.mark.parametrize("mode", ["guided", "blind", "control"])
def test_likelihood_mask_and_gradients(mode):
    torch.set_num_threads(1)
    env = IKEnv(control=mode == "control")
    obs, _ = env.reset(seed=11000000)
    model = IKActorCritic(env.arm.limits)
    inputs = torch.from_numpy(obs).repeat(64, 1)
    if mode == "blind":
        model.format = model.blind_format
        changed = inputs.clone()
        changed[:, 149:163] += .2
        for x, y in zip(model(inputs), model(changed)):
            torch.testing.assert_close(x, y)
    with torch.no_grad():
        actions, old, value, (joints, fractions) = model.sample(inputs)
    if mode == "control":
        assert (actions[:, 0] >= 7).all()
    assert np.all((joints >= 1) & (joints <= 7))
    assert np.all(np.abs(fractions) <= 1.)
    new, ent, estimate = model.evaluate_actions(inputs, actions)
    torch.testing.assert_close(old, new)
    torch.testing.assert_close(estimate, value)
    (new + ent + estimate).mean().backward()
    assert all(torch.isfinite(p.grad).all() for p in model.parameters())


@pytest.mark.parametrize("seed,stage", [(11000000, "direct"), (11000022, "refine"),
                                        (11000342, "refine_failed")])
def test_combined(seed, stage):
    torch.set_num_threads(1)
    experiment = Experiment(["combined"])
    scene = experiment.layout(seed)
    row = experiment.run("combined", seed, scene)
    assert row["stage"] == stage
    assert not row["collision"] and row["steps"] <= 32
    assert row["success"] == (stage != "refine_failed")
    if row["success"]:
        verify(Scene(make_arm()), scene, row)
    else:
        assert 1 < row["distance_mm"] <= 40


def test_ik_training_modes():
    for name in ("--ik", "--ik-control", "--ik-blind"):
        args = parse_args([name])
        assert args.ik and args.arc and args.hybrid and args.multi
    with pytest.raises(SystemExit):
        parse_args(["--ik-control", "--ik-blind"])
