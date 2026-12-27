import json
from pathlib import Path
from xml.etree import ElementTree as ET
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.audit18 import audit
from arm7.phase18 import (Controlled, FACTORS, NativeArc, SOURCE, candidates, placed,
                          trial)
from arm7.plot18 import figure
from arm7.prefix18 import trial as prefix_trial
from arm7.report18 import load_runs, paired, report

CASES = {r["seed"]: r for r in records(SOURCE)}
DATA = Path("examples/phase18")


def test_candidate_controls():
    assert candidates(0., 70., (-20., 60.)) == [-15., 15., 35., 60.]
    assert candidates(0., 30., (-90., 90.)) == [-60., -35., -15., 15., 35., 60.]
    coarse = candidates(4., 76., (-30., 100.))
    dense = candidates(4., 76., (-30., 100.), True)
    assert set(coarse) < set(dense) and 40. in coarse
    assert 4. not in dense and 76. not in dense


@pytest.mark.parametrize("method", FACTORS)
def test_entry_restrictions_do_not_shrink_witness_domain(method):
    item = CASES[22250037]
    arc = NativeArc(placed(item["robot"], item["scene"]))
    solver = Controlled(arc, item["fixed_target"], method=method)
    solver.forward = {0: [], 2: []}
    solver.backward = {solver.active: []}
    layer = solver.make_layer(0)
    assert not solver.warm
    assert set(layer.entry) == ({0} if method.endswith("first") else {0, 2})
    assert layer.domain == [tuple(arc.arm.limits[0])]
    if method.startswith("grid"):
        assert all(lo == hi for lo, hi in layer.entry[0])
    else:
        assert layer.entry[0] == layer.domain


def test_timing_counterexample_has_independent_exclusion():
    result = audit(CASES[22250037])
    assert result["first_only"]["excluded"] and result["grid_cases_exhausted"] == 42
    assert result["paths"]["continuous_any"]["move"]["insert"] == 5


def test_cold_grid_and_continuous_split():
    result = trial(CASES[22050014], 5000, 1, FACTORS)
    assert len(result["results"]) == 4
    for name, r in result["results"].items():
        assert r["status"] == "verified" and r["audit"]["status"] == "pass"
        if name.endswith("first"):
            assert r["move"]["insert"] == 1


def test_prefix_keeps_direct_solution():
    result = prefix_trial(CASES[22200001])
    assert result["full"]["stop"] == "direct"
    assert result["prefix"]["path"] == result["full"]["path"]


def test_paired_bootstrap_is_by_scene_and_excludes_intermittent_paths():
    def row(seed, ok):
        win = dict(status="verified", ms=3., first_ms=2.,
                   audit=dict(commands=7, rotation_deg=100.))
        alt = win if ok else dict(status="time", ms=5.)
        return dict(seed=seed, robot="panda", results=dict(a=win, b=alt))
    trials = [[row(1, True), row(2, False)], [row(1, True), row(2, True)]]
    stats = paired(trials, "a", "b", np.random.default_rng(5))
    assert stats["common_all"] == 1
    assert stats["success_pp"]["delta"] == -25.
    assert stats["success_pp"]["ci95"] == [-50., 0.]
    assert stats["ms"]["delta"] == .5


def test_archived_statistics_and_svg_reproduce():
    with ZipFile(DATA/"logs.zip") as z:
        runs, _, signature = load_runs(z)
    generated = report(runs, signature)
    assert json.loads((DATA/"summary.json").read_text(encoding="utf8")) == generated
    assert figure(generated) == (DATA/"blocked.svg").read_text(encoding="utf8")
    ET.fromstring(figure(generated))
