import math
from types import SimpleNamespace

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.baselines import Budget
from arm7.exclude15 import verify
from arm7.intervals import ArcChecker, Edge
from arm7.ik import IKSolver
from arm7.phase14 import SOURCES, ReachEnv
from arm7.propagate15 import Layer, Propagation, choice, contains, intersect, remove, union
from arm7.witness15 import bands


def case(seed):
    row = next(r for r in records(SOURCES["hard"]) if r["seed"] == seed)
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=row["scene"])
    goal = next(IKSolver(env.arm).candidates(np.random.default_rng(seed)))[1]
    return ArcChecker(env.scene, resolution=1e-5), goal


def test_interval_algebra_and_choice():
    assert union([(4, 5), (0, 2), (2, 3)]) == [(0, 3), (4, 5)]
    assert intersect([(0, 2), (3, 6)], [(2, 4)]) == [(2, 2), (3, 4)]
    assert remove([(-3, 3)], -1, 1) == [(-3, -1), (1, 3)]
    assert choice([], 1, 2, .1)[0] == math.inf
    lower, x = choice([(-10, -8), (8, 12)], 4, 2, .1)
    assert lower == 8 and 8 < x < 8.05
    assert choice([(-1, 10)], 2, 6, .1) == (0., 4.)


def test_analytic_bands_wrap_and_stationary_cases():
    rng = np.random.default_rng(15)
    angles = np.linspace(-165, 165, 501)
    for _ in range(80):
        a, b, c = rng.normal(size=3)
        x = rng.uniform(-165, 165)
        intervals = bands(a, b, c, x, (-165, 165))
        t = np.deg2rad(angles-x)
        actual = [contains(intervals, v) for v in angles]
        np.testing.assert_array_equal(actual, a*np.cos(t)+b*np.sin(t) >= c)
    assert bands(0, 0, -1, 0, (0, 1)) == [(0, 1)]
    assert not bands(0, 0, 1, 0, (0, 1))


def test_disjoint_paths_preserve_a_common_angle():
    # Two orders for J2/J3 while J1 waits. One route has disjoint edge domains.
    model = SimpleNamespace(start=[0]*3, goal=[5]*3, active=7, forward={0: []},
                            backward={7: []}, epsilon=.1, arm=SimpleNamespace(
                                limits=np.tile([-90, 90], (3, 1))))
    layer = Layer(model, 0)
    layer.steps[0][1] = [(0, 2)]
    layer.steps[2][2] = [(3, 5)]
    layer.steps[0][2] = [(4, 6)]
    layer.steps[4][1] = [(5, 8)]
    layer.refresh()
    assert layer.outer == [(5, 6)]
    assert layer.route() == (0, [(0, 2), (4, 1)], 6)
    layer.exit[6] = [(2, 3)]
    layer.refresh()
    assert layer.low == math.inf


def test_unknown_never_establishes_infeasibility(monkeypatch):
    checker, goal = case(11000074)
    search = Propagation(checker, goal, warm=False)
    search.forward = search.subsets()
    search.backward = search.subsets(True)
    layer = Layer(search, 3)
    monkeypatch.setattr(checker, "check", lambda *args: Edge("unknown"))
    old = layer.low
    layer.probe()
    assert search.skips == 1 and search.unresolved <= old+.5


@pytest.mark.parametrize("seed", [11000074, 11000278, 12000081])
def test_bounds_and_fixed_endpoint(seed):
    checker, goal = case(seed)
    initial = checker.arm.data.qpos.copy()
    results = []
    for warm in (False, True):
        solver = Propagation(checker, goal, epsilon=.1, warm=warm)
        path = solver.run()
        assert solver.stop == "bounded" and solver.count_min
        assert len(path) == 8
        q = initial.copy()
        for j, angle in path:
            assert checker.can_execute_from(q, j, angle)
            q[j-1] = math.radians(angle)
        np.testing.assert_allclose(q, np.deg2rad(goal))
        np.testing.assert_array_equal(initial, checker.arm.data.qpos)
        lo, hi = solver.lower+solver.base, solver.key[1]
        assert -1e-8 <= hi-lo <= .100001
        results.append((lo, hi))
    assert max(lo for lo, _ in results) <= min(hi for _, hi in results)+1e-8


@pytest.mark.parametrize("seed", [11000173, 11000368, 12000016])
def test_no_single_split_matches_independent_subdivision(seed):
    checker, goal = case(seed)
    solver = Propagation(checker, goal, warm=False)
    assert solver.run() is None
    assert solver.stop == "excluded" and solver.count_min
    report = verify(checker, goal)
    assert report["excluded"] and not report["unresolved"]
    np.testing.assert_allclose(report["excluded_deg"], np.ptp(checker.arm.limits, axis=1))


def test_direct_and_interruptions():
    checker, goal = case(11000074)
    with pytest.raises(ValueError):
        Propagation(checker, goal, epsilon=0)
    q = checker.arm.degrees
    q[0] += .001
    solver = Propagation(checker, q)
    assert len(solver.run()) == 1 and solver.stop == "direct"
    checker.arm.meter = Budget(checks=1)
    solver = Propagation(checker, goal)
    assert solver.run() is None and solver.stop == "checks"
    assert solver.lower == 0 and not solver.count_min
