import json
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arm7 import phase16
from arm7.audit12 import records
from arm7.baselines import Budget
from arm7.env import ReachEnv
from arm7.guide16 import Guided, Hint, oracle
from arm7.ik import IKSolver
from arm7.intervals import ArcChecker
from arm7.learn16 import BINS, Predictor, angle_classes, angles, diagnostics
from arm7.report16 import compare
from arm7.phase14 import SOURCES
from arm7.phase15 import RESOLUTION
from arm7.teacher16 import features, START, VALID

WEIGHTS = phase16.DATA/"joint.npz"


def example(seed=11000074):
    return next(r for r in records(SOURCES["hard"]) if r["seed"] == seed)


def solver(item, advisor=None):
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=item["scene"])
    goal = next(IKSolver(env.arm).candidates(np.random.default_rng(item["seed"])))[1]
    env.arm.meter = Budget(checks=100000)
    return Guided(ArcChecker(env.scene, resolution=RESOLUTION), goal, advisor=advisor)


def test_no_development_seeds_in_teacher_splits():
    config = json.loads((phase16.DATA/"data.json").read_text())
    assert config["train"]["first_seed"] == START
    assert config["valid"]["first_seed"] == VALID
    assert START+config["train"]["count"] <= VALID
    for group in SOURCES.values():
        assert all(r["seed"] < START for r in records(group))


def test_numpy_prediction_shapes_and_torch_parity():
    import torch
    p = solver(example())
    p.forward, p.backward = p.subsets(), p.subsets(True)
    x = features(p)
    assert x.shape == (103,) and np.isfinite(x).all()
    model = Predictor(WEIGHTS)
    joint, angle, timing = model(x)
    assert joint.shape == (7,) and angle.shape == (7, BINS) and timing.shape == (7, 7, 3)
    y = torch.from_numpy((x-model.mean)/model.std)
    for i, (w, b) in enumerate(model.layers):
        y = torch.from_numpy(w)@y+torch.from_numpy(b)
        if i < 3:
            y = torch.nn.functional.silu(y)
    np.testing.assert_allclose(np.r_[joint, angle.ravel(), timing.ravel()], y.numpy(),
                               rtol=1e-4, atol=1e-5)


def test_conditional_angle_labels():
    x = np.zeros((3, 103), np.float32)
    x[:, 7] = -60./180
    labels = angle_classes(x, np.zeros(3, int), [-30., -68., 25.])
    predicted = angles(0., -60.)[labels]
    np.testing.assert_allclose(predicted, [-30., -68., 25.])


def test_oracle_permissions():
    expert = next(r for r in records(Path("examples/phase15/hard.jsonl"))
                  if r["seed"] == 11000074)["results"]["warm"]
    j = oracle(expert, "joint")
    assert j.order == (expert["move"]["joint"]-1,)
    assert j.timing is None and not j.path and j.angle is None
    a, t = oracle(expert, "angle"), oracle(expert, "timing")
    assert a.angle is not None and not a.path and t.angle is None and not t.path
    assert t.timing is not None and a.timing is None


def test_unusable_path_hint_is_rechecked_and_falls_back():
    p = solver(example(), lambda _: Hint((0,), path=((1, 0.), (1, 1.))+((2, 0.),)*6))
    q = p.arm.data.qpos.copy()
    assert len(p.run()) == 8
    assert p.stop == "bounded"
    np.testing.assert_array_equal(q, p.arm.data.qpos)


@pytest.mark.parametrize("mode", phase16.ONLINE)
def test_online_replay_without_teacher(mode):
    opts = SimpleNamespace(methods=[mode], weights=WEIGHTS, oracle=False, ms=2000, epsilon=.5, output=None)
    phase16.init(opts)
    assert not phase16.experts
    row = phase16.evaluate(example(), mode)
    assert row["status"] == "verified" and row["bounded"] and row["count_optimal"]
    assert row["entry_ms"]+row["initial_ms"]+row["propagation_ms"] == pytest.approx(row["ms"])
    assert row["predict_ms"] <= row["initial_ms"]


def test_skip_network_on_direct_path():
    item = records(SOURCES["dense"])[0]
    p = solver(item, lambda _: pytest.fail("network called"))
    assert len(p.run()) == 7 and p.stop == "direct"


def test_saved_validation_results_and_no_duplicate_scenes():
    root = phase16.DATA
    with np.load(root/"train.npz") as train, np.load(root/"valid.npz") as valid:
        assert len(set(train["seed"])) == len(train["seed"])
        assert len(set(valid["seed"])) == len(valid["seed"])
        assert np.all(train["seed"] < VALID) and np.all(valid["seed"] >= VALID)
    assert diagnostics(Predictor(WEIGHTS), root/"valid.npz") == json.loads(
        (root/"validation.json").read_text())


def test_bootstrap_pairs_seeds_not_repetitions():
    def result(ms):
        return dict(status="verified", audit=dict(rotation_deg=7.), ms=ms, first_ms=ms)

    trials = [{i: {"baseline": result(20), "mlp": result(10+repeat)} for i in range(4)}
              for repeat in [0, 2]]
    savings = compare(trials)["mlp"]["savings"]["baseline"]["ms"]
    assert savings == dict(count=4, mean=9., ci95=[9., 9.])
