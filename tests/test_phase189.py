import copy
import json
from zipfile import ZipFile

import numpy as np
import pytest

from arm7 import fresh189
from arm7.anytime189 import Anytime, CachedArc, plan
from arm7.baselines import Budget, Exhausted
from arm7.phase189 import SOURCE, TIMES, native_model, placed, records, validate
from arm7.replay189 import select
from arm7.report188 import DATA as PRIOR, load_results
from arm7.report189 import DATA, analyze, check_query, read_runs


def scene(seed):
    item = next(r for r in records(SOURCE) if r["seed"] == seed)
    return item, CachedArc(placed(item["robot"], item["scene"], item.get("fixed_target")))


def test_deadline_and_callback_are_safe():
    item, arc = scene(22000001)
    start = arc.arm.data.qpos.copy()
    with pytest.raises(ValueError):
        plan(arc, item["seed"], ms=float("nan"))
    result = plan(arc, item["seed"], ms=1e-10)
    assert not result["events"] and result["path"] is None and arc.arm.meter is None
    seen = []
    row = plan(arc, item["seed"], ms=2000, on_update=seen.append)
    assert row["stop"] == "direct" and row["path"] == seen[-1]["path"]
    assert seen == row["events"] and seen[0]["gap_deg"] < 1e-7
    np.testing.assert_array_equal(arc.arm.data.qpos, start)
    assert arc.arm.meter is None


def test_interrupt_after_first_keeps_plan_and_unsets_meter():
    item, arc = scene(22250001)
    stream = []

    def cancel(event):
        stream.append(event)
        raise Exhausted("interrupted")

    r = plan(arc, item["seed"], ms=5000, fixed_target=item["fixed_target"], on_update=cancel)
    assert r["stop"] == "interrupted" and r["path"] == stream[0]["path"]
    assert len(r["events"]) == 1 and arc.arm.meter is None
    check = validate(item, "test", arc, native_model(item["robot"], item["scene"]),
                     dict(target=r["target"]), r["path"])
    assert check["audit"]["status"] == "pass"


def test_no_late_publications_or_premature_gap():
    _, arc = scene(22000001)
    arc.arm.meter = Budget(ms=1000)
    events = []
    p = Anytime(arc, arc.arm.degrees, events.append)
    p.key = (2, 20.)
    p.best = [(1, 10.), (1, 0.)]
    p.k_min = 1
    p.publish()
    assert events[-1]["gap_deg"] is None and events[-1]["lower_deg"] is None
    p.k_min = 2
    p.publish()
    assert events[-1]["gap_deg"] == 20.
    arc.arm.meter.ms = 0.
    p.bound = 19.
    p.publish()
    assert len(events) == 2


def test_stored_curve_shorter_commands_take_precedence():
    _, target, early = select(22100037, 200)
    _, other, late = select(22100037, 500)
    assert target == other and (early["commands"], late["commands"]) == (9, 8)
    assert late["upper_deg"] > early["upper_deg"]
    assert early["gap_deg"] is None and late["gap_deg"] <= .5
    with pytest.raises(ValueError, match="No path"):
        select(22050074, 200)


def test_reports_recompute_and_reject_bad_records():
    with ZipFile(DATA/"logs.zip") as z:
        runs, curve, _ = read_runs(z)
    assert analyze(runs, curve) == json.loads((DATA/"summary.json").read_text())
    item = records(SOURCE)[0]
    bad = copy.deepcopy(curve[0]["results"]["anytime"])
    bad["checkpoints"]["200"] = None
    assert bad["first_ms"] < 200
    with pytest.raises(ValueError, match="Lost incumbent"):
        check_query(item, "anytime", bad, TIMES)


def test_checkpoints_agree_with_offline_bounds():
    with ZipFile(DATA/"logs.zip") as z:
        runs, curve, _ = read_runs(z)
    expected = {r["seed"]: r for r in load_results(PRIOR)}
    for rows in [*runs, curve]:
        for row in rows:
            if row["seed"] not in expected:
                continue
            old = expected[row["seed"]]
            r = row["results"]["anytime"]
            assert r["target"] == old["target"]
            for e in [r["first"], *r["checkpoints"].values()]:
                if not e:
                    continue
                assert e["min_extra"] <= old["k"] <= e["extra"]
                if e["extra"] == old["k"]:
                    assert e["upper_deg"]+1e-7 >= old["lower_deg"]
                    if e["lower_deg"] is not None:
                        assert e["lower_deg"] <= old["upper_deg"]+1e-7


def test_new_blocked_cohort():
    folder = DATA/"fresh"
    runs = fresh189.read(folder)
    assert fresh189.analyze(runs) == json.loads((folder/"summary.json").read_text())
    for rows in runs:
        for item, r in zip(records(folder/"scenes.jsonl"), rows, strict=True):
            check_query(item, "anytime", r["results"]["anytime"], (200,))
