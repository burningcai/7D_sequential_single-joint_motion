import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from arm7.arc import ARC_DIM, HORIZON_DEG
from arm7.attention import ArcActorCritic, HISTORY_END
from arm7.controller import Collision
from arm7.env import ReachEnv
from arm7.eval_multi import WithoutNewInputs, benchmark, contact_summary, contact_rates
from arm7.ppo import open_policy
from arm7.train_ppo import main

PARENT = Path("examples/phase8/policy.pt")


@pytest.fixture
def env():
    torch.set_num_threads(1)
    return ReachEnv(hybrid=True, multi=True, clearance=True, history=True, arc=True)


@pytest.mark.parametrize("shape,size", [("sphere", [.05]), ("box", [.05]*3),
                                        ("cylinder", [.05, .09])])
@pytest.mark.parametrize("sign", [-1, 1])
def test_contact_mid_arc_with_clear_endpoint(env, shape, size, sign):
    obj = dict(kind=shape, center=[.5, .5*sign, .3], size=size)
    x, _ = env.reset(options=dict(angles=[0.]*7, goal=[.5, 0., .8], obstacles=[obj]))
    arc = x[-ARC_DIM:].reshape(2, 7)
    assert arc[int(sign > 0), 0] == HORIZON_DEG
    estimate = arc[int(sign < 0), 0]
    assert 35 < estimate < 40
    assert not env.arm.data.time and not env.arm.degrees.any()
    cmds = [(1, sign*90.)]
    with pytest.raises(Collision):
        env.arm.execute(cmds)
    assert abs(env.arm.degrees[0]) == pytest.approx(estimate, abs=1.0)
    before = env.arm.degrees
    row = contact_summary(env, dict(collision=True, commands=cmds))
    assert row["collision_with_free_endpoint"] and row["collision_kind"] == "first"
    np.testing.assert_array_equal(env.arm.degrees, before)


def test_arc_permutation_joint_limit_and_reset(env):
    check_env(env, skip_render_check=True)
    env.set_level(4)
    x, _ = env.reset(seed=22)
    assert x.shape == (HISTORY_END + ARC_DIM,)
    assert (x[-ARC_DIM:] >= 0.).all() and (x[-ARC_DIM:] <= HORIZON_DEG).all()
    opts = dict(angles=env.arm.degrees, goal=env.arm.goal, obstacles=env.scene.objects[::-1])
    np.testing.assert_allclose(x[-ARC_DIM:], env.reset(options=opts)[0][-ARC_DIM:])
    env.set_level(1)
    y, _ = env.reset(seed=25)
    assert len(env.arc.centers) == 1
    np.testing.assert_array_equal(y, env.reset(seed=25)[0])


def test_arc_transfer_gradient_and_no_guard(env, monkeypatch):
    _, parent, _ = open_policy(PARENT)
    model = ArcActorCritic(env.arm.limits)
    model.transfer(parent.model)
    env.set_level(4)
    x = torch.from_numpy(np.stack([env.reset(seed=i)[0] for i in range(10)]))
    for a, b in zip(parent.model(x[:, :HISTORY_END]), WithoutNewInputs(model)(x), strict=True):
        torch.testing.assert_close(a, b)
    logits, mu, scale, value = model(x)
    assert (logits < parent.model(x[:, :HISTORY_END])[0] - .1).any()
    assert torch.isfinite(logits).all()
    (logits.sum()+mu.sum()+scale.sum()+value.sum()).backward()
    assert model.risk_gain.grad.abs() > 0
    assert model.arc_head[-1].weight.grad.abs().sum() > 0
    assert model.trunk[0].weight.grad[:, -ARC_DIM:].abs().sum() > 0
    monkeypatch.setattr(env.arm, "can_execute", lambda *a: pytest.fail("unexpected pre-check"))
    from arm7.hybrid import HybridPolicy
    action, _, rejected = HybridPolicy(env, model).choose(np.random.default_rng(8), guard=False)
    assert not rejected and env.action_space.contains(action)


def test_arc_train_load_and_paired_contact_rates():
    with TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp)/"run"
        main(["--arc", "--efficiency", "--init", str(PARENT), "--device", "cpu",
              "--envs", "1", "--updates", "2", "--rollout", "48", "--epochs", "1",
              "--output", str(out)])
        env, policy, _ = open_policy(out / "policy.pt")
        assert env.arc and type(policy.model) is ArcActorCritic
        report = benchmark(out / "policy.pt", PARENT, out / "eval", 47, 3,
                           level_only=4, raw_only=True)["levels"]["4"]
        rows = [json.loads(line) for line in (out / "eval/episodes.jsonl").read_text().splitlines()]
        assert len(rows) == 9
        for agent in ("history", "arc", "ablated"):
            records = [r for r in rows if r["agent"] == agent]
            stats = contact_rates(records)
            assert stats == report[agent+"_raw"]["contacts"]
            assert sum(stats[k]["collisions"] for k in ("first", "switch", "repeat")) == sum(
                r["collision"] for r in records)
            assert all(sum(r["attempts"].values()) == r["steps"] for r in records)
