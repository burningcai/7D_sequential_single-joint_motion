import csv
import json
from math import sqrt

import pytest

from arm7.phase1829 import Cost, ROOT, crossover, motion, run
from arm7.plot1829 import render


def test_absolute_targets_and_revisiting_axes():
    path = motion([10, 0, 20], [(1, 40), (3, 0), (1, 10), (1, -5)])
    assert path.degrees == (30, 20, 30, 15)
    assert (path.switches, path.hops) == (2, 4)
    assert path.time(Cost(speed=50, hop=25)) == 1900+40+80+100
    assert motion([0], []).time(Cost()) == 0
    assert motion([0], [(1, 9)]).time(Cost(tick=10)) == 110
    with pytest.raises(ValueError):
        motion([10], [(1, 10)])
    with pytest.raises(ValueError):
        motion([10], [(0, 15)])


def test_rest_to_rest_and_invalid_inputs():
    model = Cost(speed=90, acceleration=360)
    assert model.segment(1) == pytest.approx(2000*sqrt(1/360))
    assert model.segment(22.5) == 500
    assert model.segment(90) == 1250
    for kwargs in [dict(speed=0), dict(command=-2), dict(switch=float("nan")),
                   dict(acceleration=5, tick=10)]:
        with pytest.raises(ValueError):
            Cost(**kwargs)


@pytest.mark.parametrize("intercept,slope,expected", [
    (-6, 3, ("above", 2)), (6, -3, ("below", 2)), (0, 0, ("tie", None)),
    (-1, 0, ("never", None)), (1, 0, ("always", None)), (1, 1, ("always", None)),
    (-1, -1, ("never", None)), (0, 2, ("above", 0)),
])
def test_crossover(intercept, slope, expected):
    assert crossover(intercept, slope) == expected


def test_recompute_archive_and_pairing(tmp_path):
    output = tmp_path/"rerun"
    run(output)
    for name in ("summary.json", "pairs.csv", "calls.csv"):
        assert (ROOT/name).read_bytes() == (output/name).read_bytes()
    assert render(output) == (ROOT/"explorer.html").read_text(encoding="utf8")
    s = json.loads((output/"summary.json").read_bytes())
    assert len(s["controller_replay"]) == 6
    assert sum(m["calls"] for m in s["methods"].values()) == 6912
    assert sum(m["solved"] for m in s["methods"].values()) == 6517
    assert sum(m["commands"] for m in s["methods"].values()) == 39918
    p = s["pairs"][0]
    assert p["paired"] == 369
    for pair in s["pairs"]:
        counts = pair["by_robot"].values()
        assert sum(x["both"] for x in counts) == pair["paired"]
        assert sum(x["both"]+x["ref_only"]+x["alt_only"]+x["neither"] for x in counts) == pair["scenes"]
        for result in pair["metrics"].values():
            assert result["faster"]+result["tied"]+result["slower"] == pair["paired"]
    with (output/"pairs.csv").open(encoding="utf8", newline="") as f:
        rows = [r for r in csv.DictReader(f) if r["reference"] == "guard64"]
    assert len(rows) == 369
    for r in rows:
        assert float(r["fixed_50"]) == pytest.approx(float(r["fixed_0"])+50*float(r["commands"]))
    assert float(next(r for r in rows if r["seed"] == "37000006")["threshold_ms"]) == pytest.approx(68.24915)
    assert p["metrics"]["fixed_50"]["faster"] == 324
    assert s["methods"]["sparse"]["completed"]["2000"] == 812
