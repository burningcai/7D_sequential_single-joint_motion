import copy
import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.baselines import Budget, Exhausted
from arm7.optimize185 import OptimizedConnect, cost, waypoints
from arm7.phase185 import SOURCE, trial
from arm7.report185 import DATA, analyze, check_trial, read_runs
from arm7.sets185 import check_rows, verify


def toy(free):
    arm = SimpleNamespace(degrees=np.zeros(2), meter=Budget(ms=1000))
    arc = SimpleNamespace(arm=arm, can_execute_from=free, unknown=0, queries=0)
    return OptimizedConnect(arc, np.array([40., 30.]), np.random.default_rng(1))


def test_order_shortcut_backtracks_and_preserves_target():
    solver = toy(lambda q, j, t: j == 2 or q[1] > 0)
    path = solver.accept([(1, -40.), (2, 30.), (1, 40.)])
    reduced = solver.shorten(path)
    assert reduced == [(2, 30.), (1, 40.)]
    assert solver.first == path
    assert cost(solver.start, reduced) == (2, 70.)
    np.testing.assert_allclose(waypoints(solver.start, reduced)[-1], solver.goal)


def test_refinement_rechecks_intervening_joint():
    def free(q, j, t):
        if j == 2:
            return np.rad2deg(q[0]) <= -10.
        return t <= 0. or q[1] > 0
    solver = toy(free)
    original = solver.accept([(1, -40.), (2, 30.), (1, 40.)])
    path = solver.refine(original)
    assert -10.1 < path[0][1] <= -10.
    assert cost(solver.start, path) < cost(solver.start, original)
    np.testing.assert_array_equal(waypoints(solver.start, path)[-1], solver.goal)


def test_time_exhaustion_during_shortcut_retains_first(monkeypatch):
    def expired(q, j, t):
        raise Exhausted("time")
    solver = toy(expired)
    path = [(1, -10.), (2, 30.), (1, 40.)]
    monkeypatch.setattr("arm7.optimize185.connect", lambda *a, **kw: path)
    assert solver.run() == solver.first == path
    assert solver.stop == "time"
    assert solver.improvements == 0


def test_random_restart_and_no_stale_incumbent(monkeypatch):
    flags = []
    def fake(*args, random_start, **kwargs):
        flags.append(random_start)
        return [(1, 40.), (2, 30.)] if random_start else None
    monkeypatch.setattr("arm7.optimize185.connect", fake)
    solver = toy(lambda *args: True)
    assert solver.run() == [(1, 40.), (2, 30.)]
    assert flags == [False, True]
    assert solver.stop == "lower_bound"


def test_roundoff_does_not_add_a_command():
    solver = toy(lambda *args: True)
    solver.arm.degrees[1] = 30.+1e-14
    other = OptimizedConnect(solver.arc, solver.goal, solver.rng)
    assert other.changed == 1
    assert other.shorten([(2, 25.), (1, 40.), (2, 30.)]) == [(1, 40.)]


@pytest.mark.parametrize("seed", [22000005, 22150003, 22250002])
def test_native_prefix_and_retained_path(seed):
    item = next(r for r in records(SOURCE) if r["seed"] == seed)
    row = trial(item, ms=500)
    a, b = (row["results"][k] for k in ("rrt_first", "rrt_opt"))
    assert a["audit"]["status"] == b["audit"]["status"] == "pass"
    check_trial([row], [item])
    bad = copy.deepcopy(row)
    bad["results"]["rrt_opt"]["audit"]["commands"] += 10
    with pytest.raises(ValueError):
        check_trial([bad], [item])


def test_holdout_has_no_scene_or_seed_overlap():
    root = DATA/"frozen"
    rows = records(verify(root))
    assert len(rows) == 576
    with pytest.raises(ValueError):
        check_rows(rows[:1]+rows[:-1])
    rows[0]["scene"] = records(SOURCE)[0]["scene"]
    with pytest.raises(ValueError):
        check_rows(rows)


def test_paired_archive_and_report():
    with ZipFile(DATA/"results"/"logs.zip") as archive:
        runs, _, seal = read_runs(archive, DATA/"frozen")
    report = analyze(runs, seal)
    stored = json.loads((DATA/"results"/"summary.json").read_text(encoding="utf8"))
    assert report == stored
    for g in ("position", "blocked"):
        comparison = report["test"][g]["all"]["pairs"][0]
        for key in ("commands", "rotation_deg"):
            assert sum(comparison[key][k] for k in ("lower", "tied", "higher")) == comparison["common_all"]
