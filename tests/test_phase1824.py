from collections import Counter, defaultdict
from itertools import product
import json
from math import comb, inf
from pathlib import Path
import random

import pytest

from arm7.finite1824 import (
    Cell, Status, bounds, classify, groups, parameterize, route, search_layer, size, slots,
)
from arm7.phase1824 import layer_size, staircase, staircase_endpoint, summary

F, X, U = Status.VERIFIED, Status.EXCLUDED, Status.UNKNOWN


def all_words(n, k):
    indexed = defaultdict(list)
    for w in product(range(n), repeat=k):
        if all(i != j for i, j in zip(w, w[1:])):
            indexed[tuple(w.count(i) for i in range(n))].append(w)
    return indexed


@pytest.mark.parametrize("n,limit", [(1, 5), (2, 8), (3, 6), (4, 5), (6, 4), (7, 4)])
def test_partition_and_parameter_bijection(n, limit):
    for k in range(limit+1):
        expected = all_words(n, k)
        assert Counter(groups(n, k)) == Counter(expected.keys())
        for counts, words in expected.items():
            for word in words:
                path = [(j+1, t+1.) for t, j in enumerate(word)]
                m, x = parameterize(n, path)
                assert m == counts and sorted(x) == list(range(1, k+1))
                cell = Cell((0.,)*n, slots(m), tuple((a, a) for a in x), x)
                q, r = [0.]*n, [0]*n
                for j, angle in path:
                    assert x[cell.target_slot(r, j-1)] == angle
                    q[j-1] = angle
                    r[j-1] += 1
                    assert cell.pose(r) == tuple(q)
                    assert cell.intervals(r) == tuple((a, a) for a in q)
        if k:
            totals = layer_size(n, k)["total"]
            assert totals.get("words", 0) == sum(map(len, expected.values()))


def test_last_axis_matters_and_cannot_mix_inner_and_outer_paths():
    # Only BA can reach (1,1) in the outer graph. BAA is not reduced.
    assert route((2, 1), lambda r, j: X if r == (0, 0) and j == 0 else F) == (X, ())
    # AB is possible but unconfirmed. BA is confirmed. ABA stays unknown.
    assert route((2, 1), lambda r, j: U if r == (0, 0) and j == 0 else F) == (U, ())
    assert route((2, 1), lambda *_: F) == (F, (0, 1, 0))


def test_masks_match_explicit_permutations_under_mixed_edge_labels():
    rng = random.Random(1824)
    for k in range(1, 7):
        for counts, words in all_words(3, k).items():
            for _ in range(15):
                labels = {}
                accepted = []
                possible = False
                for w in words:
                    r, statuses = [0]*3, []
                    for j in w:
                        statuses.append(labels.setdefault((tuple(r), j), rng.choice([F, X, U])))
                        r[j] += 1
                    possible |= X not in statuses
                    if all(s is F for s in statuses):
                        accepted.append(w)
                calls = Counter()

                def edge(r, j):
                    calls[r, j] += 1
                    # Reachable dead ends may not appear in any complete word.
                    return labels.get((r, j), F)

                status, path = route(counts, edge)
                assert status is (F if accepted else U if possible else X)
                assert path in accepted if accepted else path == ()
                assert all(v == 1 for v in calls.values())


def test_distinct_probes_never_form_a_witness():
    # First sweep requires x < 0, second needs x > 0. Other order blocked.
    def sweep(c, r, j):
        if r == (0, 0) and j == 1:
            return X
        return F if (c.point[0] < 0 if j == 0 else c.point[0] > 0) else U

    for x in (-.5, 0., .5):
        cell = Cell((-2., -2.), slots((1, 1)), ((-1., 1.), (1., 1.)), (x, 1.))
        assert classify(cell, lambda *_: F, sweep) == (U, ())


def test_turn_back_zero_width_and_probe_failures():
    both = lambda *_: F
    # ABA with A back at its start, and the temporary point independent of final A.
    c = Cell((0., 0.), slots((2, 1)), ((0., 0.), (1., 1.), (2., 2.)), (0., 1., 2.))
    assert classify(c, both, both) == (F, ((1, 2.), (2, 1.), (1, 0.)))
    assert classify(c, lambda *_: U, both) == (U, ())
    for domain, result in [((0., 0.), X), ((-1., 1.), U)]:
        c = Cell((0.,), slots((1,)), (domain,), (0.,))
        assert classify(c, both, both) == (result, ())
    with pytest.raises(ValueError):
        classify(Cell((0.,), ((0,),), ((0., 1.),), (2.,)), both, both)


def test_driver_subdivision_partial_roots_and_budget_exhaustion():
    def target(c, r):
        lo, hi = c.box[0]
        if not lo <= .75 <= hi:
            return X
        return F if c.point[0] == .75 else U

    def run(budget, width=0.):
        return search_layer((0.,), ((0., 1.),), 1, target, lambda *_: F,
                            max_boxes=budget, min_width=width)

    assert run(0).status is U and run(2).status is U and run(10, 1.).status is U
    assert run(3).path == ((1, .75),)
    for budget, status in [(2, U), (3, X)]:
        result = search_layer((0.,)*3, ((0., 1.),)*3, 1, lambda *_: X, lambda *_: U,
                              max_boxes=budget)
        assert result.status is status
    assert search_layer((0.,), ((0., 1.),), 0, lambda *_: F, lambda *_: X,
                        max_boxes=1).status is F


def test_bounds_are_from_closed_prefix_or_independent_bound():
    assert bounds({}, at_goal=True) == (0, 0)
    assert bounds({}, at_goal=False) == (1, inf)
    assert bounds({1: X, 2: U, 3: X, 4: F}, at_goal=False) == (2, 4)
    assert bounds({1: X, 3: X}, at_goal=False, geometric=3, witness=5) == (3, 5)
    assert bounds({1: X, 2: X, 3: X}, at_goal=False, witness=4) == (4, 4)
    with pytest.raises(ValueError):
        bounds({1: X, 2: X}, at_goal=False, witness=2)


def test_unfiltered_grid_formulas():
    for n, k in product(range(1, 5), range(1, 6)):
        sizes = [size(m) for m in product(range(k+1), repeat=n) if sum(m) == k]
        assert len(sizes) == comb(n+k-1, k)
        assert sum(v for v, _ in sizes) == comb(2*n+k-1, k)
        assert sum(e for _, e in sizes) == n*comb(2*n+k-2, k-1)


def test_empty_word_and_no_admissible_words():
    for n in (1, 2, 7):
        assert layer_size(n, 0)["total"] == dict(groups=1, words=1, vertices=1, edges=0)
    assert layer_size(1, 2)["total"] == dict(groups=0, words=0, vertices=0, edges=0)


def test_disk_membership_alone_does_not_verify_a_staircase_endpoint():
    box = ((1.4375, 1.5625), (1.5, 1.5))
    for x, expected in ((1.4375, U), (1.5, F), (1.5625, F)):
        c = Cell((0., 0.), slots((1, 1)), box, (x, 1.5))
        assert staircase_endpoint(c, (1, 1)) is expected


def test_continuous_four_command_example():
    report = staircase()
    assert report["interval"] == (4, 4)
    assert report["layers"][-1]["path"] == ((1, 1.), (2, 1.), (1, 1.5), (2, 1.5))
    # Even a verified fourth layer cannot jump over a truncated second layer.
    assert staircase(max_boxes=5)["interval"] == (2, 4)


def test_frozen_singletons_and_geometry_counts():
    expected = json.loads(Path("examples/phase1824/summary.json").read_bytes())
    assert json.loads(json.dumps(summary())) == expected
    assert sum(expected["singleton_replays"].values()) == 344
    assert expected["grids"]["7"]["4"]["total"] == dict(
        groups=161, words=1512, vertices=2009, edges=3472)
