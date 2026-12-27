import math
from collections import Counter

import numpy as np
import pytest

from arm7.audit12 import DATA, Verifier, fingerprint, records
from arm7.baselines import Budget
from arm7.env import ReachEnv
from arm7.ik import IKSolver
from arm7.intervals import ArcChecker
from arm7.phase14 import SOURCES, summarize
from arm7.timing14 import classify
from arm7.yield14 import YieldSearch, candidates, excess


def setup(seed, checks=15000):
    row = next(r for r in records(DATA/"hard.jsonl") if r["seed"] == seed)
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(seed=seed, options=row["scene"])
    arm = env.arm
    target = next(IKSolver(arm).candidates(np.random.default_rng(seed)))[1]
    arm.meter = Budget(checks=checks)
    return row, ArcChecker(env.scene), target


def test_candidates_and_detour_cost():
    for a, b in [(7., -15.), (-15., 7.)]:
        xs = list(candidates(a, b, -21, 10))
        assert all(-21 <= x <= 10 for x in xs)
        assert xs[0] == -4
        for x in xs:
            assert excess(x, a, b) == pytest.approx(abs(a-x)+abs(x-b)-abs(a-b))
    assert all(11 <= x <= 12 for x in candidates(-3, 5, 11, 12))


def test_direct_dominates_and_invalid_goals():
    _, checker, _ = setup(11000074)
    goal = checker.arm.degrees
    assert YieldSearch(checker, goal).run() == []
    goal[1] += .01
    search = YieldSearch(checker, goal)
    assert search.run() == [(2, goal[1])]
    assert search.stop == "direct" and search.move is None
    with pytest.raises(ValueError):
        YieldSearch(checker, goal[:-1])
    goal[3] = float("inf")
    with pytest.raises(ValueError):
        YieldSearch(checker, goal)


@pytest.mark.parametrize("seed", [11000074, 11000278, 12000081])
def test_order_and_no_live_mutation(seed):
    row, checker, target = setup(seed, 30000)
    arm = checker.arm
    q = arm.data.qpos.copy()
    tcp = arm.tcp
    search = YieldSearch(checker, target)
    path = search.run()
    assert len(path) == 8 and search.key[0] == 8
    m = search.move
    assert m["insert"]+1 < m["restore"]
    assert Counter(j for j, _ in path)[m["joint"]] == 2
    assert path[m["insert"]-1] == (m["joint"], m["angle"])
    assert path[m["restore"]-1] == (m["joint"], target[m["joint"]-1])
    assert search.key[1] == pytest.approx(np.sum(abs(target-search.start))+m["extra_deg"])
    np.testing.assert_array_equal(arm.data.qpos, q)
    np.testing.assert_array_equal(arm.tcp, tcp)
    arm.meter = None
    for j, t in path:
        assert checker.can_execute_from(q, j, t)
        q[j-1] = math.radians(t)
    np.testing.assert_allclose(np.rad2deg(q), target)
    assert Verifier().replay(row["scene"], path)["success"]
    if seed == 11000278:
        assert search.stop == "monotone_split" and m["extra_deg"] == 0
    if seed == 11000074:
        assert m["insert"] > 1 and search.stop == "checks"


def test_budget_before_any_solution():
    _, checker, target = setup(11000074, 1)
    search = YieldSearch(checker, target)
    assert search.run() is None and search.stop == "checks"
    assert checker.arm.meter.checks == 1


def test_layer_excludes_first_only_timing():
    row, checker, target = setup(11000074)
    solver = YieldSearch(checker, target)
    f, b = solver.subsets(), solver.subsets(reverse=True)
    angle = solver.start[3]-60.
    hit = solver.layer(f, b, 3, angle)
    assert hit is not None
    s, end, mid = hit
    solver.accept_bridge(f, b, s, end, 3, angle, mid)
    assert solver.move["insert"] > 1
    assert Verifier().replay(row["scene"], solver.best)["success"]
    first = YieldSearch(checker, target, first_only=True)
    assert first.layer(f, b, 3, angle) is None


def test_failure_summary():
    failure = dict(status="no_endpoint", stop="no_endpoint", ms=1., checks=1, distance_queries=0)
    summary = summarize([dict(results=dict(rrt=failure, any=failure))])
    assert summary["methods"]["any"]["first_solution_ms"] is None
    assert summary["paired_with_any"]["rrt"]["both"] == 0


def test_timing_control():
    row, _, _ = setup(11000074)
    env = ReachEnv(hybrid=True, multi=True)
    record = classify(row, env, ArcChecker(env.scene), Verifier())
    assert record["status"] == "middle_only"
    assert record["move"]["insert"] > 1
    assert env.arm.meter is None


def test_extra_dev_group_is_disjoint():
    import json
    fresh = SOURCES["fresh"]
    seeds = {r["seed"] for r in records(fresh)}
    assert seeds == set(range(17000000, 17000256))
    for k, source in SOURCES.items():
        if k != "fresh":
            assert not seeds.intersection(r["seed"] for r in records(source))
    summary = json.loads(fresh.with_suffix(".json").read_text())["report"]["fresh"]
    assert fingerprint(fresh) == summary["sha256"]
