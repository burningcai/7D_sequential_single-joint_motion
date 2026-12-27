import copy
import json
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.baselines import Exhausted
from arm7.multi1810 import CachedArc, FOLLOWUP, METHODS, plan
from arm7.phase1810 import DATA, SOURCE, placed, records, validate, native_model, NativeArc
from arm7.replay1810 import select
from arm7.report1810 import analyze, check, read


def scene(seed):
    item = next(i for i in records(SOURCE) if i["seed"] == seed)
    return item, CachedArc(placed(item["robot"], item["scene"], item.get("fixed_target")))


def test_cutoff_and_interrupt_keep_first_endpoint():
    item, arc = scene(22000001)
    seed = item["seed"]
    q = arc.arm.data.qpos.copy()
    for ms in (0, float("inf"), float("nan")):
        with pytest.raises(ValueError):
            plan(arc, seed, ms=ms)
    with pytest.raises(ValueError):
        plan(arc, seed, method="missing")
    for method in sorted(set(METHODS + FOLLOWUP)):
        tiny = plan(arc, seed, method=method, ms=1e-10)
        assert tiny["path"] is None and tiny["target"] is None
        assert not tiny["events"] and arc.arm.meter is None
    seen = []

    def cancel(e):
        seen.append(e.copy())
        e.clear()
        raise Exhausted("cancel")

    row = plan(arc, seed, method="guard64", ms=2000, on_update=cancel)
    assert row["stop"] == "cancel" and row["events"] == seen
    assert row["target"] == seen[0]["target"] and row["path"] == seen[0]["path"]
    assert arc.arm.meter is None
    np.testing.assert_array_equal(q, arc.arm.data.qpos)


def test_more_attempts_same_first_valid_endpoint():
    item, arc = scene(22200033)
    rows = [plan(arc, item["seed"], method=m, ms=2000) for m in ("first8", "first64", "direct64")]
    a, b, c = rows
    assert a["stop"] == "no_endpoint" and a["attempts"] == 8
    assert b["attempts"] == 19 and b["events"][0]["attempt"] == 19
    assert b["first_target"] == c["first_target"] and c["attempts"] == 64
    assert c["path"] and all(e["extra"] == 0 for e in c["events"])


def test_fixed_goal_cannot_switch():
    item, arc = scene(22250001)
    row = plan(arc, item["seed"], fixed_target=item["fixed_target"], ms=2000, method="guard64")
    assert row["attempts"] == row["endpoints"] == 0
    assert row["events"] and all(list(e["target"]) == item["fixed_target"] for e in row["events"])


def test_guard_keeps_improvements_across_targets():
    item, arc = scene(22000011)
    row = plan(arc, item["seed"], method="guard64", ms=2000)
    events = row["events"]
    assert events[0]["attempt"] == 26 and events[-1]["attempt"] == 43
    assert events[0]["commands"] > events[-1]["commands"]
    assert events[0]["target"] != events[-1]["target"] == row["target"]
    for a, b in zip(events, events[1:]):
        assert a["ms"] <= b["ms"] <= 2000
        assert (a["commands"], a["rotation_deg"]) > (b["commands"], b["rotation_deg"])
    for e in (events[0], events[-1]):
        validate(item, "guard64", NativeArc(arc.arm), native_model(item["robot"], item["scene"]),
                 dict(target=e["target"]), e["path"])


def test_archive_and_rejection_of_changed_goal_or_late_path():
    seeds = set()
    for folder in (DATA, DATA/"followup"):
        with ZipFile(folder/"logs.zip") as z:
            scenes, trials, _ = read(z)
        assert analyze(trials) == json.loads((folder/"summary.json").read_text())
        for items in scenes.values():
            assert seeds.isdisjoint(i["seed"] for i in items)
            seeds.update(i["seed"] for i in items)
    item = scenes["followup"][0]
    row = trials["followup"][0][0]["results"]["guard64"]
    assert row["status"] == "verified"
    bad = copy.deepcopy(row)
    bad["target"][0] += 1
    with pytest.raises(ValueError, match="endpoint"):
        check(item, "guard64", bad)
    bad = copy.deepcopy(row)
    bad["best_ms"] = 201.
    with pytest.raises(ValueError, match="Late"):
        check(item, "guard64", bad)


def test_replay_uses_event_specific_target():
    first = select(33000016, "guard64", at="first")
    best = select(33000016, "guard64")
    assert first[1] != best[1]
    assert first[2]["attempt"] == 2 and best[2]["attempt"] == 20
    assert len(first[2]["path"]) == 9 and len(best[2]["path"]) == 7
