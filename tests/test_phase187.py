import json
from itertools import product
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

from arm7 import boxes187
from arm7.audit12 import fingerprint, records
from arm7.baselines import Budget
from arm7.boxes187 import BoxSearch, crossing, minimum, stages, travel
from arm7.compare187 import contrast, load
from arm7.intervals import Edge
from arm7.phase175 import validate
from arm7.phase187 import (INPUTS, MODES, NativeArc, cases, native_model, placed,
                           summarize)

DATA = Path("examples/phase187")


def case(seed):
    return next(c for c in cases() if c[0]["seed"] == seed)


@pytest.mark.parametrize("axes,end", [((1, 2), (3, -2)), ((1, 1), (3, -2)),
                                      ((1,), (0, -2))])
def test_variation_lower_bound_attained(axes, end):
    seq = stages((0., 1.), end, axes)
    for box in product([(-6, -3), (-1, 3), (5, 8)], repeat=len(axes)):
        values = []
        for sample in product(*(range(a, b+1) for a, b in box)):
            path = [(j, boxes187.at(stage, sample)) for j, chain in enumerate(seq, 1)
                    for stage in chain[1:]]
            values.append(travel((0., 1.), path))
        assert minimum(seq, box) == min(values)


def test_projected_witness_encloses_every_direction():
    box = ((-20., 30.), (-10., 50.))
    for a, b in [(0, 1), (1, 0), (0, -15.), (22., 1)]:
        for witness in (-60., 0., 15., 60.):
            _, (lo, hi) = crossing(a, b, witness, (5., 20.), box)
            for pair in product(*(np.linspace(*bounds, 7) for bounds in box)):
                x, y = sorted((boxes187.at(a, pair), boxes187.at(b, pair)))
                assert lo <= min(max(witness, x), y) <= hi


def toy(check):
    arm = SimpleNamespace(degrees=np.array([-2., -2.]), limits=np.array([[-2., 2.]]*2),
                          _validate=lambda j, t: None, meter=None)
    return SimpleNamespace(arm=arm, check=check)


def test_unknown_never_prunes_or_accepts_and_dag_can_change_order():
    arc = toy(lambda q, j, t: Edge("unknown" if j == 1 and q[1] < 0 else "free"))
    order = [1, 2, 1, 2]
    fixed = BoxSearch(arc, [2., 2.], [1, 2], order=order)
    result = fixed.run(width=5)
    assert result["stop"] == "unresolved" and result["path"] is None
    assert result["lower_deg"] == 8 and result["rejected"] == 0
    full = BoxSearch(arc, [2., 2.], [1, 2]).run()
    assert full["stop"] == "bounded" and full["path"][0][0] == 2
    assert full["upper_deg"] == full["lower_deg"] == 8


def test_invalid_multiplicities():
    with pytest.raises(ValueError):
        stages([0., 0.], [0., 10.], [1, 2])
    with pytest.raises(ValueError):
        BoxSearch(toy(None), [2., 2.], [1, 2], order=[1, 1, 1, 2])


def test_interruption_retains_live_bound_and_incumbent():
    item, goal, source, _ = case(22200048)
    arm = placed(item["robot"], item["scene"])
    path = source["path"]
    order = [j for j, _ in path]
    arc = NativeArc(arm)
    p = BoxSearch(arc, goal, [1, 1], order=order, incumbent=path)
    arm.meter = Budget(checks=0)
    r = p.run()
    assert r["stop"] == "checks" and r["cells"] == 0
    assert r["upper_deg"] == pytest.approx(source["rotation_deg"])
    assert r["lower_deg"] == pytest.approx(sum(abs(arm.degrees-goal)))
    assert r["gap_deg"] > 0 and list(map(list, r["path"])) == path


def test_uniform_two_angle_witnesses_on_native_robot(monkeypatch):
    item, goal, source, _ = case(22250001)
    arm = placed(item["robot"], item["scene"], item["fixed_target"])
    arc = NativeArc(arm)
    original = boxes187.obstructed
    checked = 0

    def challenge(checker, q, ranges):
        nonlocal checked
        result = original(checker, q, ranges)
        if result and len(ranges) == 2:
            checked += 1
            for values in product(*(np.linspace(*bounds, 3) for _, bounds in ranges)):
                config = np.array(q)
                for (j, _), value in zip(ranges, values):
                    config[j] = value
                arm._probe.qpos[:] = np.deg2rad(config)
                arm.check_position(arm._probe)
                assert arm._probe.ncon
        return result

    monkeypatch.setattr(boxes187, "obstructed", challenge)
    order = [j for j, _ in source["path"]]
    result = BoxSearch(arc, goal, [1, 3], order=order).run()
    assert result["stop"] == "bounded" and result["gap_deg"] <= .5
    assert checked == result["two_dimensional"] > 0
    assert result["upper_deg"] < source["rotation_deg"]


def test_contrast_reproducible():
    values = [contrast(row) for row in load(DATA)]
    assert values == json.loads((DATA/"contrasts.json").read_text())
    assert sum(v["guaranteed_saving_deg"] > 0 for v in values) == 8


@pytest.mark.parametrize("folder", [DATA, DATA/"without_refine"])
def test_phase187_archive_and_replay(folder):
    rows = records(folder/"episodes.jsonl")
    report = json.loads((folder/"summary.json").read_text())
    assert report["log_sha256"] == fingerprint(folder/"episodes.jsonl")
    assert report["inputs"] == {p.as_posix(): fingerprint(p) for p in INPUTS}
    assert summarize(rows, report["time_ms"])["methods"] == report["methods"]
    for row, (item, goal, source, excluded) in zip(rows, cases(), strict=True):
        assert row["seed"] == item["seed"] and row["fewer_excluded"] == excluded
        arc = NativeArc(placed(item["robot"], item["scene"], item.get("fixed_target")))
        model = native_model(item["robot"], item["scene"])
        for mode in MODES:
            v = row["results"][mode]
            assert v["target"] == goal and v["status"] == "verified"
            checked = validate(item, mode, arc, model, dict(target=goal), v["path"])
            assert checked["audit"]["rotation_deg"] == pytest.approx(v["upper_deg"])
            assert v["lower_deg"] <= source["rotation_deg"]+1e-8
            assert v["upper_deg"]-v["lower_deg"] == pytest.approx(v["gap_deg"])
            if v["stop"] == "bounded":
                assert v["gap_deg"] <= report["epsilon_deg"]+1e-10
            if mode != "reorder":
                assert [j for j, _ in source["path"]] == [j for j, _ in v["path"]]
        results = row["results"]
        assert results["reorder"]["lower_deg"] <= min(
            results[m]["upper_deg"] for m in MODES)+1e-8
