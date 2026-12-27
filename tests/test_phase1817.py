import copy
import json
from pathlib import Path
from types import SimpleNamespace
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.baselines import Budget, Exhausted
from arm7.optimize185 import OptimizedConnect
from arm7.phase1817 import AngleOnly, cases
from arm7.report1817 import analyze, check, load, matched


def local(free):
    arm = SimpleNamespace(meter=Budget(), degrees=np.zeros(2))
    arc = SimpleNamespace(arm=arm, can_execute_from=free)
    paths = []
    solver = AngleOnly(arc, np.array([15., 10.]), np.random.default_rng(1), paths.append)
    return solver, paths


def test_local_changes_only_repeated_angle_and_checks_middle_edge():
    # J2 is blocked until J1 reaches 25 degrees, even though the J1 endpoints are free.
    solver, paths = local(lambda q, j, x: j != 2 or np.rad2deg(q[0]) >= 25.)
    initial = [(1, 45.), (2, 10.), (1, 15.)]
    assert AngleOnly.refine is OptimizedConnect.refine
    solver.refine(initial)
    assert solver.tweaks == 10 and solver.shortcuts == solver.trees == 0
    assert 25 <= paths[-1][0][1] < 25.06
    assert all(p[1:] == initial[1:] for p in paths)
    assert initial[0][1] == 45.


def test_local_never_reorders_and_respects_deadline():
    solver, paths = local(lambda *args: True)
    solver.refine([(1, -10.), (2, 10.), (1, 15.)])
    assert paths == [[(2, 10.), (1, 15.)]]
    assert solver.shortcuts == 0
    solver.meter.ms = 0
    with pytest.raises(Exhausted):
        solver.refine([(1, 45.), (2, 10.), (1, 15.)])
    assert len(paths) == 1


def test_equal_matching_uses_all_repetitions():
    def row(n):
        return dict(seed=1, robot="panda", results={
            m: dict(status="verified", path=[None]*k, audit=dict(commands=k, rotation_deg=120.),
                    first_ms=1.) for m, k in (("mann", 7), ("refined", n), ("anytime", 7))})
    trials = [[row(7)], [row(8)], [row(7)]]
    assert len(list(matched(trials, ("refined", "anytime")))) == 1
    assert not list(matched(trials, ("refined", "anytime"), equal=True))
    assert len(list(matched(trials, ("mann", "anytime"), equal=True))) == 1


def test_archive():
    from arm7.plot1817 import figure
    root = Path("examples/phase1817")
    with ZipFile(root/"logs.zip") as archive:
        runs, _ = load(archive)
    result = analyze(runs)
    assert result == json.loads((root/"summary.json").read_text(encoding="utf8"))
    svg = figure(result)
    assert svg == (root/"comparison.svg").read_text(encoding="utf8")
    ET.fromstring(svg)
    assert sum(len(batch) for batches in runs.values() for batch in batches) == 648
    i = next(i for i, row in enumerate(runs[200][0]) if "path" in row["results"]["refined"])
    for edit in (dict(best_ms=201.), dict(target=[]), dict(before_deg=-1.), dict(refine_ms=1e6)):
        row = copy.deepcopy(runs[200][0][i])
        row["results"]["refined"].update(edit)
        with pytest.raises(ValueError):
            check(row, *cases(200)[i], 200, 1)
