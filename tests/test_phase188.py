import copy
from math import comb

import numpy as np
import pytest

from arm7.allpairs188 import AllPairs, Family, allocation, allocations
from arm7.baselines import Budget
from arm7.boxes187 import BoxSearch, stages
from arm7.phase188 import DATA, NativeArc, inputs, placed
from arm7.report188 import check, load_results


@pytest.mark.parametrize("n,d", [(7, 7), (7, 6), (6, 5), (4, 1), (3, 0)])
def test_complete_multiplicities(n, d):
    start = [0.]*n
    goal = [5.]*d + [0.]*(n-d)
    pairs = allocations(start, goal)
    assert len(pairs) == len(set(pairs)) == comb(d+1, 2)+n-d
    assert {(j,) for j in range(d+1, n+1)} <= set(pairs)
    for axes in pairs:
        seq = stages(start, goal, axes)
        path = [(j, t) for j, s in enumerate(seq, 1) for t in s[1:]]
        assert len(path) == d+2
        assert allocation(path) == axes


def problem(seed):
    item, goal, previous, _ = next(c for c in inputs() if c[0]["seed"] == seed)
    arm = placed(item["robot"], item["scene"], goal)
    return arm, goal, previous


@pytest.mark.parametrize("limit,stop", [(0, "checks"), (None, "cells")])
def test_partial_search_keeps_all_lower_bounds(limit, stop):
    arm, goal, previous = problem(22200048)
    solver = AllPairs(NativeArc(arm), goal, previous["path"])
    arm.meter = Budget(checks=limit)
    result = solver.run(max_cells=1)
    assert result["stop"] == stop
    assert len(result["families"]) == 16
    assert result["lower_deg"] == pytest.approx(sum(abs(arm.degrees-goal)))
    assert result["upper_deg"] == pytest.approx(previous["upper_deg"])
    assert result["gap_deg"] > .5
    assert list(map(list, result["path"])) == previous["path"]


def test_complete_search_finds_monotone_pair():
    arm, goal, previous = problem(22250001)
    solver = AllPairs(NativeArc(arm), goal, previous["path"])
    original = arm.data.qpos.copy()
    arm.meter = Budget()
    r = solver.run(max_cells=1000)
    assert r["stop"] == "bounded" and r["axes"] != solver.initial
    assert r["upper_deg"] == pytest.approx(sum(abs(arm.degrees-goal)))
    assert r["lower_deg"] == pytest.approx(r["upper_deg"])
    np.testing.assert_array_equal(arm.data.qpos, original)


def test_deeper_contact_covers_shallow_first_hit():
    arm, goal, _ = problem(22000048)
    arc = NativeArc(arm)
    f = Family(arc, goal, (3, 5), None, {}, {})
    box = ((1.8484191954473042, 1.8494989586647526), (41.94325374187737, 41.94430268355619))
    point = tuple(.5*(a+b) for a, b in box)
    pose = (goal[0], goal[1], 0, f.start[3], 1, f.start[5], f.start[6])
    assert BoxSearch.edge(f, pose, 3, goal[3], point, box)
    assert f.edge(pose, 3, goal[3], point, box) is None
    assert f.stats["deep_rejections"] == 1
    for x in np.linspace(*box[0], 5):
        for y in np.linspace(*box[1], 5):
            q = np.deg2rad([goal[0], goal[1], x, f.start[3], y, f.start[5], f.start[6]])
            assert arc.check(q, 4, goal[3]).status == "contact"


def test_archive_and_independent_replay():
    rows = load_results(DATA, replay=True)
    assert len(rows) == 11
    basic = load_results(DATA/"basic", replay=True)
    for a, b in zip(rows, basic, strict=True):
        assert a["seed"] == b["seed"]
        assert max(a["lower_deg"], b["lower_deg"]) <= min(a["upper_deg"], b["upper_deg"])+1e-8
        assert a["stop"] == "bounded"
    hard = next(r for r in basic if r["seed"] == 22000048)
    assert hard["stop"] == "unresolved" and hard["gap_deg"] > .5
    assert sum(len(r["families"]) for r in rows) == 206
    single = [r for r in rows if r["k"] == 1]
    assert len(single) == 1 and single[0]["seed"] == 22100037
    assert single[0]["audit"]["commands"] == 8
    for row in rows:
        if row["k"] == 2 and row["stop"] == "bounded":
            assert all(f["lower_deg"] >= row["upper_deg"]-.500000001 for f in row["families"])
    bad = copy.deepcopy(rows[0])
    bad["families"].pop()
    with pytest.raises(ValueError, match="coverage"):
        check(bad, inputs()[0])
