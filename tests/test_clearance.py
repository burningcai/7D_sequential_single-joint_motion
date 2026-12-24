import json
from pathlib import Path
from tempfile import TemporaryDirectory
from xml.etree import ElementTree

import numpy as np
import pytest
import torch
from gymnasium.utils.env_checker import check_env

from arm7.attention import ClearanceActorCritic
from arm7.clearance_plot import ClearancePlot
from arm7.env import ReachEnv
from arm7.eval_multi import benchmark, paired_change
from arm7.ppo import open_policy
from arm7.scene import GAP_LIMIT, LINK_OBS_DIM, OBS_DIM
from arm7.train_ppo import curriculum, main

PARENT = Path("examples/phase6/policy.pt")


@pytest.fixture
def env():
    torch.set_num_threads(1)
    return ReachEnv(multi=True, hybrid=True, clearance=True)


@pytest.mark.parametrize("kind,size", [("sphere", [.04]), ("box", [.05, .04, .06]),
                                       ("cylinder", [.04, .06])])
def test_known_link_gap_and_turn_direction(env, kind, size):
    def observe(y, angle=0.):
        obj = dict(kind=kind, center=[.5, y, .3], size=size)
        return env.reset(options=dict(goal=[.6, .3, .3], obstacles=[obj],
                                      angles=[angle] + [0.]*6))[0]
    x = observe(.13)
    # At zero angles the fourth link lies on the x axis at z=0.3.
    assert x.shape == (LINK_OBS_DIM,)
    assert x[OBS_DIM + 3] == pytest.approx(.13 - .04 - .036, abs=1e-5)
    np.testing.assert_allclose(x[OBS_DIM + 7:-14], GAP_LIMIT)
    assert x[-14] > 0 and x[-7] == 0
    assert observe(.13, .1)[OBS_DIM + 3] < x[OBS_DIM + 3]
    mirrored = observe(-.13)
    assert mirrored[-14] == 0 and mirrored[-7] == pytest.approx(x[-14], abs=1e-5)
    assert env.arm.data.time == 0 and not env.arm.degrees.any()


def test_clearance_transfer_and_gradients(env):
    check_env(env, skip_render_check=True)
    _, parent, _ = open_policy(PARENT)
    model = ClearanceActorCritic(env.arm.limits)
    model.transfer(parent.model)
    env.set_level(4)
    x = torch.from_numpy(np.stack([env.reset(seed=i)[0] for i in range(8)]))
    for old, new in zip(parent.model(x[:, :OBS_DIM]), model(x), strict=True):
        torch.testing.assert_close(old, new)
    loss = sum(y.square().mean() for y in model(x))
    loss.backward()
    assert model.adjust[-1].weight.grad.abs().sum() > 0
    assert model.trunk[0].weight.grad[:, 48:].abs().sum() > 0


def test_clearance_order_and_mask(env):
    model = ClearanceActorCritic(env.arm.limits)
    env.set_level(4)
    env.reset(seed=83)
    scene = dict(goal=env.arm.goal, angles=env.arm.degrees, obstacles=env.scene.objects[:3])
    a = torch.from_numpy(env.reset(options=scene)[0])
    scene["obstacles"] = scene["obstacles"][::-1]
    b = torch.from_numpy(env.reset(options=scene)[0])
    b[OBS_DIM + 21:-14] = -10.  # invalid fourth slot must not affect closest gap
    torch.testing.assert_close(model.inputs(a), model.inputs(b))
    torch.testing.assert_close(a[-14:], b[-14:])


def test_paired_change():
    a = [dict(success=x) for x in (0, 0, 1, 1)]
    b = [dict(success=x) for x in (1, 1, 0, 1)]
    change = paired_change(a, b, "success")
    assert change["delta"] == .25 and change["before_only"] == 1 and change["after_only"] == 2
    assert paired_change(a, a, "success")["ci95"] == [0., 0.]


def test_plot_records_executed_samples(env):
    env.reset(options=dict(angles=[0.]*7, goal=[.5, .25, .3],
                           obstacles=[dict(kind="sphere", center=[.5, .13, .3], size=[.04])]))
    plot = ClearancePlot(env)
    env.arm.execute([(1, 2.)], lambda joint, _: plot.record(joint))
    with TemporaryDirectory(dir=".") as tmp:
        path = Path(tmp) / "gaps.svg"
        closest = plot.save(path, dict(success=True))
        assert ElementTree.parse(path).getroot().tag.endswith("svg")
        assert closest["link"] == 4 and closest["obstacle"] == 1
        assert closest["gap_cm"] < 5.4
        assert closest["time_s"] == env.arm.data.time


def test_train_load_and_match_clearance():
    assert [curriculum(i, 500, True) for i in (1, 100, 101, 500)] == [3, 3, 4, 4]
    with TemporaryDirectory(dir=".") as tmp:
        out = Path(tmp) / "smoke"
        main(["--clearance", "--efficiency", "--init", str(PARENT), "--device", "cpu",
              "--envs", "1", "--updates", "2", "--rollout", "36", "--epochs", "1",
              "--output", str(out)])
        env, agent, _ = open_policy(out / "policy.pt")
        assert env.clearance and isinstance(agent.model, ClearanceActorCritic)
        report = benchmark(out / "policy.pt", PARENT, out / "eval", 71, 2)
        assert report["levels"]["4"]["clearance_guard"]["collisions"] == 0
        rows = [json.loads(line) for line in (out / "eval/episodes.jsonl").read_text().splitlines()]
        assert len(rows) == 56
        for seed in range(71, 79):
            group = [r for r in rows if r["seed"] == seed]
            assert len(group) == 7
            assert sum(r["agent"] == "ablated" for r in group) == 1
            for r in group:
                for name in ("angles", "goal", "obstacles"):
                    assert r[name] == group[0][name]
                if r["mode"] == "raw":
                    assert r["rejected"] == r["recovery_steps"] == 0
