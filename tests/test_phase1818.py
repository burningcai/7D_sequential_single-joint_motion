import copy
import json
from xml.etree import ElementTree as ET

import pytest

from arm7.phase1818 import EPSILON, MODES, TIMES, inputs
from arm7.plot1818 import figure
from arm7.report1818 import DATA, analyze, inspect, load


@pytest.fixture(scope="module")
def archive():
    return load(DATA, replay=True)


def test_diagnostics(archive):
    result = analyze(*archive)
    assert result == json.loads((DATA/"summary.json").read_text(encoding="utf8"))
    assert result["n"] == 9 and result["k2"] == 7
    assert result["matches_200"] == 27
    assert {r["seed"] for r in result["per_scene"] if r["k"] == 1} == {31150039, 31150030}
    for r in result["per_scene"]:
        assert all(0 <= r["bounds"][m]["gap_deg"] <= EPSILON+1e-10 for m in MODES)
        for e in r["effects"].values():
            assert e["min_deg"]-1e-8 <= e["saved_deg"] <= e["max_deg"]+1e-8
        assert sum(e["saved_deg"] for e in r["effects"].values()) == pytest.approx(
            r["reference_deg"]-r["bounds"]["all"]["upper_deg"])
    gaps = [result["times"][str(t)]["k2_gap_to_offline_deg"] for t in TIMES]
    assert gaps == sorted(gaps, reverse=True)
    assert result["times"]["500"]["shorter"] == 6
    assert result["times"]["500"]["confirmed"] == 27
    svg = figure(result)
    assert svg == (DATA/"comparison.svg").read_text(encoding="utf8")
    ET.fromstring(svg)


@pytest.mark.parametrize("wrong", ["order", "allocation", "late", "gap", "target"])
def test_invalid_records(archive, wrong):
    rows, curves, _ = archive
    row = copy.deepcopy(rows[0])
    runs = [copy.deepcopy(t[0]) for t in curves]
    if wrong == "order":
        row["stages"]["fixed"]["path"].reverse()
    elif wrong == "allocation":
        row["stages"]["all"]["families"].pop()
    elif wrong == "late":
        runs[0]["checkpoints"]["200"]["ms"] = 201.
    elif wrong == "gap":
        runs[0]["checkpoints"]["500"]["gap_deg"] = 0.
    else:
        row["target"][0] += .1
    with pytest.raises(ValueError):
        inspect(inputs()[0], row, runs)
