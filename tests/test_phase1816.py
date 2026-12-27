import copy
import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.anytime189 import CachedArc
from arm7.baselines import Budget
from arm7.mann1816 import Fractal, gap, merge, realign
from arm7.phase1816 import cases, placed
from arm7.plot1816 import figure
from arm7.report1816 import analyze, check, load


def test_segments():
    assert gap([(0.1, False), (0.2, True), (0.6, False), (0.8, False)]) == (.7, .1, .2)
    assert gap([(0.1, True), (1., True)]) == (None, 0., .1)
    assert merge([0, 0], [(1, 1), (2, 5), (2, 0), (1, -1)]) == [(1, -1)]


def test_alignment_checks_bridge_and_shift():
    path = [(1, 2.), (2, 3.), (1, 4.)]
    start = np.zeros(2)
    for stop in (1, 2, None):
        calls, updates = [], []

        def free(q, cmd):
            calls.append((q.copy(), cmd))
            return len(calls) != stop

        out = realign(start, path, np.random.default_rng(10), free, updates.append)
        assert len(calls) == (stop or 2)
        if stop:
            assert out == path and not updates
        else:
            assert sorted(out) == [(1, 4.), (2, 3.)] and updates == [out]


def test_child_pathlet_avoids_blocked_axis_and_returns():
    _, item = cases(200)[0]
    arm = placed(item["robot"], item["scene"], item["fixed_target"])
    arm.meter = Budget(ms=5000)
    planner = Fractal(CachedArc(arm), np.array(item["fixed_target"]), np.random.default_rng(17))
    # A synthetic wall across J1 at J2=0. All initial single-axis direct moves fail.
    planner.limits = np.array([[-90., 90.], [-90., 90.]])
    planner.sample = lambda q, i, end: [(.5, False), (1., False)]
    planner.free = lambda q, cmd: cmd[0] == 2 or abs(q[1]) > 1.
    route = planner.route(np.zeros(2), np.array([20., 0.]))
    assert planner.children == 1
    assert [c[0] for c in route] == [2, 1, 2]
    assert route[-1][1] == 0. and route[1][1] == 20.


def test_paired_archive_and_rejections():
    folder = Path("examples/phase1816")
    with ZipFile(folder/"logs.zip") as archive:
        runs, _ = load(archive)
    report = analyze(runs)
    assert report == json.loads((folder/"summary.json").read_text(encoding="utf8"))
    svg = figure(runs)
    assert svg == (folder/"comparison.svg").read_text(encoding="utf8")
    assert len(ET.fromstring(svg).findall(".//{*}g/{*}title")) == (
        report["200"]["contrasts"]["mann"]["same_commands"]["n"])
    assert [len(run) for run in runs[200]] == [168]*3
    i = next(i for i, r in enumerate(runs[200][0]) if "path" in r["results"]["mann"])
    for edit in (dict(best_ms=201.), dict(target=[]), dict(raw_deg=0.), dict(status="no_plan")):
        row = copy.deepcopy(runs[200][0][i])
        row["results"]["mann"].update(edit)
        with pytest.raises(ValueError):
            check(row, *cases(200)[i], 200, 1)
