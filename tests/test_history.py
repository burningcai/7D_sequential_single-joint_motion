import json
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from arm7.attention import HistoryActorCritic
from arm7.efficiency import MotionCosts
from arm7.env import ReachEnv
from arm7.eval_multi import WithoutNewInputs, benchmark, timeout_flags
from arm7.history import HISTORY_DIM, IDLE_COST, MotionHistory, REPEAT_COST
from arm7.ppo import open_policy
from arm7.rollout import CollectStats
from arm7.scene import LINK_OBS_DIM
from arm7.train_ppo import main

PARENT = Path("examples/phase7/policy.pt")
KWARGS = dict(hybrid=True, multi=True, clearance=True)
SCENE = dict(angles=[0.]*7, goal=[.5, .25, .3],
             obstacles=[dict(kind="sphere", center=[-.5, .13, .3], size=[.04])])


def test_stall_cost_preserves_useful_repeats_and_detours():
    h = MotionHistory()
    assert [h.record(3, 1., .001) for _ in range(3)] == [0., 0., REPEAT_COST]
    h.reset()
    assert [h.record(j, 1., -.001) for j in (1, 2, 1, 2)] == [0., 0., 0., IDLE_COST]
    h.reset()
    assert all(h.record(4, 3., .01) == 0 for _ in range(6))
    assert all(h.record(4, 10., -.01) == 0 for _ in range(6))
    assert h.rows[:, 3].all() and h.rows[:, :7].sum() == 4


def test_history_step_and_reset():
    e = ReachEnv(history=True, **KWARGS)
    check_env(e, skip_render_check=True)
    x, _ = e.reset(options=SCENE)
    assert x.size == LINK_OBS_DIM + HISTORY_DIM and not x[LINK_OBS_DIM:].any()
    start = e.distance
    a = (1, np.array([.05], np.float32))
    x, _, _, _, _ = e.step(a)
    newest = x[LINK_OBS_DIM:LINK_OBS_DIM+10]
    assert newest[0] == 1 and newest[7] == pytest.approx(e.arm.degrees[0]/30.)
    assert newest[8] == pytest.approx((start-e.distance)/.05)
    x, *_ = e.step((4, np.array([-.02], np.float32)))
    assert x[LINK_OBS_DIM+3] == 1
    np.testing.assert_array_equal(x[LINK_OBS_DIM+10:LINK_OBS_DIM+20], newest)
    assert not e.reset(options=SCENE)[0][LINK_OBS_DIM:].any()


def test_stall_cost_applied_once_and_does_not_change_clearance():
    envs = [CollectStats(history=h, costs=MotionCosts(), **KWARGS) for h in (False, True)]
    for e in envs:
        e.reset(options=SCENE)
    for i in range(4):
        old, new = [e.step((1, np.zeros(1, np.float32))) for e in envs]
        np.testing.assert_array_equal(old[0], new[0][:LINK_OBS_DIM])
        assert old[1] - new[1] == pytest.approx(REPEAT_COST if i >= 2 else 0.)
    assert envs[1].stall_steps == 2
    envs[1].reset(options=SCENE)
    assert envs[1].stall_steps == 0


def test_history_transfer_gradients_and_ablation():
    torch.set_num_threads(1)
    e = ReachEnv(history=True, **KWARGS)
    _, parent, _ = open_policy(PARENT)
    model = HistoryActorCritic(e.arm.limits)
    model.transfer(parent.model)
    e.reset(options=SCENE)
    x = torch.from_numpy(np.stack([e.step((j, np.array([.02], np.float32)))[0]
                                   for j in (1, 3, 4)]))
    for a, b in zip(parent.model(x[:, :LINK_OBS_DIM]), model(x), strict=True):
        torch.testing.assert_close(a, b)
    sum(y.square().mean() for y in model(x)).backward()
    assert model.memory[-1].weight.grad.abs().sum() > 0
    assert model.trunk[0].weight.grad[:, -HISTORY_DIM:].abs().sum() > 0
    with torch.no_grad():
        model.memory[-1].weight.fill_(.2)
    empty = x.clone()
    empty[:, LINK_OBS_DIM:] = 0
    assert not torch.allclose(model(x)[0], model(empty)[0])
    for a, b in zip(WithoutNewInputs(model)(x), model(empty), strict=True):
        torch.testing.assert_close(a, b)
    assert x[:, LINK_OBS_DIM:].abs().sum() > 0


def test_repeated_timeout_requires_eight_commands_and_timeout():
    row = dict(success=False, collision=False, blocked=False, commands=[[2, 5.]]*8)
    assert timeout_flags(row)["repeated_timeout"]
    for key in ("success", "collision", "blocked"):
        assert not timeout_flags(dict(row, **{key: True}))["repeated_timeout"]
    assert not timeout_flags(dict(row, commands=row["commands"][:7]))["repeated_timeout"]
    assert not timeout_flags(dict(row, commands=row["commands"]+[[1, 0.]]))["repeated_timeout"]


def test_history_train_load_and_compare():
    with TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp) / "smoke"
        main(["--history", "--efficiency", "--init", str(PARENT), "--device", "cpu",
              "--envs", "2", "--updates", "2", "--rollout", "48", "--epochs", "1",
              "--output", str(out)])
        env, policy, _ = open_policy(out / "policy.pt")
        assert env.history and type(policy.model) is HistoryActorCritic
        report = benchmark(out / "policy.pt", PARENT, out / "eval", 33, 2,
                           level_only=4, raw_only=True)
        assert list(report["levels"]) == ["4"]
        assert "repeated_timeout" in report["levels"]["4"]["paired_raw"]
        rows = [json.loads(line) for line in (out / "eval/episodes.jsonl").read_text().splitlines()]
        assert len(rows) == 6 and {r["seed"] for r in rows} == {33, 34}
        assert {r["agent"] for r in rows} == {"clearance", "history", "ablated"}
        assert all(not r["rejected"] and not r["recovery_steps"] for r in rows)
