import copy
import json
from pathlib import Path
from xml.etree import ElementTree
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.phase1820 import METHODS, PER_ROBOT, ROBOTS, cases, check_scenes, orders
from arm7.report1820 import analyze, check, evaluate, load


ROOT = Path("examples/phase1820")


def test_balanced_order_and_cohort():
    for repeat in (1, 2, 3):
        plan = list(orders(repeat))
        assert len(plan) == len(ROBOTS)*PER_ROBOT
        for i in range(len(ROBOTS)):
            part = plan[i*PER_ROBOT:(i+1)*PER_ROBOT]
            assert part.count(METHODS) == part.count(METHODS[::-1]) == PER_ROBOT//2
    with ZipFile(ROOT/"logs.zip") as archive:
        scenes = [json.loads(line) for line in archive.read("scenes.jsonl").splitlines()]
    check_scenes(scenes)
    changed = copy.deepcopy(scenes)
    changed[0]["scene"] = cases(200)[0][1]["scene"]
    with pytest.raises(ValueError):
        check_scenes(changed)
    with pytest.raises(ValueError):
        check_scenes([scenes[0], *scenes[:-1]])


def test_equal_count_uses_scene_as_unit():
    def row(seed, i, diff):
        def result(n, angle):
            return dict(status="verified", ms=20., first_ms=2., checks=1, tested=0, path=[0]*n,
                        extra=n-7, audit=dict(commands=n, rotation_deg=angle))
        return dict(seed=seed, repeat=i, robot="panda", budget=200,
                    results=dict(anytime=result(9, 100.), order=result(9+diff, 100.-i)))
    trials = [[row(1, i, 0), row(2, i, int(i == 2))] for i in (1, 2, 3)]
    data, scenes = evaluate(trials, np.random.default_rng(0))
    assert data["paired"]["common_all"] == 2
    assert data["commands"] == dict(fewer=0, equal=5, more=1)
    assert data["equal"]["n"] == data["double"]["n"] == 1
    assert scenes[0]["seed"] == 1 and data["equal"]["mean"] == 2.


def test_archive_and_rejection():
    from arm7.plot1820 import figure
    with ZipFile(ROOT/"logs.zip") as archive:
        trials, files = load(archive)
    with ZipFile("examples/phase1819/logs.zip") as previous:
        original = json.loads(previous.read("config.json"))["settings"]["code"]
    frozen = json.loads(files["settings.json"])["code"]
    assert all(frozen[module] == digest for module, digest in original.items())
    assert sum(len(t) for t in trials)*len(METHODS) == 1728
    report = analyze(trials)
    assert report == json.loads((ROOT/"summary.json").read_text(encoding="utf8"))
    svg = figure(report)
    assert svg == (ROOT/"comparison.svg").read_text(encoding="utf8")
    ElementTree.fromstring(svg)
    items = [json.loads(line) for line in files["scenes.jsonl"].splitlines()]
    i = next(i for i, r in enumerate(trials[0]) if r["results"]["order"]["tested"])
    order = list(orders(1))[i]
    for edit in (dict(target=[]), dict(best_ms=201.), dict(upper_deg=-1.),
                 dict(pairs=[[1, 2], [2, 3]]), dict(status="no_plan")):
        bad = copy.deepcopy(trials[0][i])
        bad["results"]["order"].update(edit)
        with pytest.raises(ValueError):
            check(bad, items[i], order, 200, 1)
    with pytest.raises(ValueError):
        check(trials[0][i], items[i], order[::-1], 200, 1)
