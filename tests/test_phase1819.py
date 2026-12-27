import copy
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.baselines import Exhausted
from arm7.phase1819 import METHODS, CachedArc, cases, placed
from arm7.plot1819 import figure
from arm7.report1819 import analyze, check, load
from arm7.schedule1819 import Meter, Scheduled, SliceEnd, allowance, plan, templates


def scene():
    _, item = cases(200)[0]
    goal = item["fixed_target"]
    return CachedArc(placed(item["robot"], item["scene"], goal)), goal


def test_order_and_diversity():
    windows = [(2, 2, 3, 0, 3), (3, 3, 7, 0, 7), (5, 5, 31, 0, 31)]
    assert templates(windows, (0, 2), False) == [((0, 2), [(0, 7)])]
    assert [p for p, _ in templates(windows, (0, 2), True)] == [(0, 2), (0, 1), (1, 2)]
    assert allowance("order", 100, 100, False) == allowance("diverse", 100, 100, True) == 30
    assert allowance("adaptive", 200, .5, True) == 0
    assert (0 < allowance("adaptive", 80, 5, False) < allowance("adaptive", 80, 90, False)
            < allowance("adaptive", 80, 90, True) < 80)


def test_deadlines_and_restoration():
    arc, goal = scene()
    q = arc.arm.data.qpos.copy()
    with pytest.raises(ValueError):
        plan(arc, goal, variant="unknown")
    with pytest.raises(ValueError):
        plan(arc, goal, ms=float("nan"))
    with pytest.raises(ValueError):
        plan(arc, goal[:-1])
    assert arc.arm.meter is None
    result = plan(arc, goal, ms=1.e-10)
    assert not result["events"] and arc.arm.meter is None
    np.testing.assert_array_equal(arc.arm.data.qpos, q)
    meter = arc.arm.meter = Meter(ms=5000)
    with pytest.raises(ValueError):
        plan(arc, goal)
    meter.until = 0
    with pytest.raises(SliceEnd):
        meter.tick()
    meter.ms = 0
    with pytest.raises(Exhausted):
        meter.tick()


def test_slice_preserves_incumbent_and_outer_search(monkeypatch):
    arc, goal = scene()
    meter = arc.arm.meter = Meter(ms=5000)
    search = Scheduled(arc, goal, lambda v: None, "adaptive")
    search.source = "candidates"
    search.best = [(1, 0.)]*(len(search.bits)+2)
    search.key = len(search.best), search.base+80.
    before = list(search.best)

    def interrupt():
        assert search.source == "polish" and meter.until < meter.ms
        raise SliceEnd

    monkeypatch.setattr(search, "explore", interrupt)
    search.polish()
    assert search.source == "candidates" and meter.until is None and search.best == before
    meter.tick()


def test_archive_and_invalid_records():
    root = Path("examples/phase1819")
    with ZipFile(root/"logs.zip") as archive:
        runs, _ = load(archive)
    result = analyze(runs)
    assert result == json.loads((root/"summary.json").read_text(encoding="utf8"))
    svg = figure(result)
    assert svg == (root/"comparison.svg").read_text(encoding="utf8")
    ElementTree.fromstring(svg)
    assert sum(len(r["results"]) for batch in runs[200] for r in batch) == 2520
    assert len(METHODS) == 5
    selected = {v["seed"] for v in result["double"]["scenes"]}
    for batch in runs[200]:
        for row in batch:
            if row["seed"] in selected:
                assert all(row["results"][m]["extra"] == 2 for m in METHODS if m != "refined")
    i = next(i for i, r in enumerate(runs[200][0]) if r["results"]["order"]["tested"])
    for edit in (dict(best_ms=201.), dict(target=[]), dict(upper_deg=-10.), dict(polish_ms=500.),
                 dict(pairs=[[1, 2], [2, 3]])):
        row = copy.deepcopy(runs[200][0][i])
        row["results"]["order"].update(edit)
        with pytest.raises(ValueError):
            check(row, *cases(200)[i], 200, 1)
