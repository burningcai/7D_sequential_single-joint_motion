from copy import deepcopy
import json

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.intervals import Edge
from arm7.phase1826 import PRIOR, ROOT, placed, verify_path
from arm7.refine1826 import priorities, solve
from arm7.report1826 import check_result, summary
from arm7.triples1812 import Geometry


def scene(seed):
    return next(r for r in records(PRIOR/"scenes.jsonl") if r["seed"] == seed)


def test_collision_priority_only_discards_swept_coordinate_for_mandatory_hit():
    box = ((0., 10.), (40., 45.), (50., 60.))
    assert priorities((0, 1), 0, 2, box, Edge("contact", 30.)) == {1}
    assert priorities((2, 1), 0, 0, box, Edge("blocked", 30.)) == {1}
    assert priorities((0, 1), 0, 2, box, Edge("contact", 5.)) == {0, 1, 2}
    assert priorities((0, 1), 0, 2, box, Edge("uncertain")) == {0, 1, 2}


def test_budget_limits_never_skip_the_unclosed_prefix():
    item = scene(38200013)
    arm = placed(item["robot"], item["scene"])
    r = solve(arm, limit=1)
    assert r["lower"] == 1 and r["upper"] is None
    assert all(s["status"] == "UNKNOWN" for s in r["stages"])
    check_result(r, 6, ())
    with pytest.raises(ValueError):
        solve(arm, cap=0)
    assert arm.meter is None


def test_tolerance_ball_witness_and_independent_replay():
    item = scene(38200013)
    arm = placed(item["robot"], item["scene"])
    r = solve(arm)
    check_result(r, 6, r["path"])
    assert r["lower"] == r["upper"] == 4
    assert [j for j, _ in r["path"]] == [1, 4, 3, 1]
    assert r["stages"][-1]["parts"]["2+1+1"]["boundary_hit"]
    audit = verify_path(item, arm, r["path"])
    assert .94 < audit["error_mm"] <= 1.
    early = solve(arm, cap=192, boundary=False)
    assert early["lower"] == 4 and early["upper"] is None
    assert early["stages"][-1]["parts"]["2+1+1"]["open"] > 0


def test_incomplete_fourth_layer_cannot_raise_bound():
    row = next(r for r in records(ROOT/"cases.jsonl") if r["seed"] == 37200055)
    r = deepcopy(row["search"])
    part = r["stages"][-1]["parts"]["2+1+1"]
    part["collision"] -= 1
    part["cells"] -= 1
    part["open"] += 1
    with pytest.raises(ValueError, match="layer conclusion"):
        check_result(r, 6, ())
    r["stages"][-1]["status"] = "UNKNOWN"
    with pytest.raises(ValueError, match="interval"):
        check_result(r, 6, ())
    r["lower"] = 4
    check_result(r, 6, ())


def test_restart_does_not_double_count_preview(monkeypatch):
    import arm7.refine1826 as core
    item = scene(38200013)
    arm = placed(item["robot"], item["scene"])
    # Force a short provisional pass and leave work in both fourth-layer groups.
    monkeypatch.setattr(core, "PREVIEW", 2)
    result = core.solve(arm, cap=5, boundary=False)
    part = result["stages"][-1]["parts"]["2+1+1"]
    assert part["preview"]["cells"] == 2 and part["cells"] == 5
    assert part["roots"] == part["preview"]["roots"] == 60
    assert result["upper"] is None and result["lower"] <= 4
    check_result(result, 6, ())


def test_boundary_probes_stay_inside_box_and_retain_temporary_angle():
    from arm7.refine1826 import boundary_probes
    item = scene(38200013)
    geo = Geometry(placed(item["robot"], item["scene"]))
    ids = (0, 2, 3)
    center = (-43.07511, 157.11823, 136.50859, 90.)
    box = tuple((x-1, x+1) for x in center)
    trials = list(boundary_probes(geo, ids, box, center))
    assert trials and all(x[-1] == center[-1] for x in trials)
    assert all(a <= t <= b for x in trials for t, (a, b) in zip(x, box))
    assert all(np.isfinite(x).all() for x in trials)


def test_archive_matches_five_command_checks_and_graph_counts():
    report = summary()
    assert report == json.loads((ROOT/"summary.json").read_bytes())
    assert report["cohorts"]["cohort72"]["intervals"] == {"3,3": 55, "4,4": 17}
    assert report["cohorts"]["gap17"]["intervals"] == {"4,4": 14, "5,5": 3}
    for rec in report["five"]:
        assert len(rec["path"]) == 5 and rec["error_mm"] <= 1
        assert not any(v["open"] for v in rec["parts"].values())
