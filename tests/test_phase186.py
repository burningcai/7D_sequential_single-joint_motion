import json
from pathlib import Path
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.audit186 import ActiveAxes, audit
from arm7.baselines import Budget, Exhausted
from arm7.multisplit186 import DoubleBridge, MultiSplit, angles, interior_orders
from arm7.phase186 import SOURCE, NativeArc, native_model, pattern, placed, solve
from arm7.pruning186 import ExactOnly, measure
from arm7.report186 import analyze, check_trial, read_runs

DATA = Path("examples/phase186")


def scene(seed):
    return next(r for r in records(SOURCE) if r["seed"] == seed)


def test_order_and_angles():
    assert set(interior_orders(7, 0, 0)) == {(1, 0, 2), (2, 0, 1)}
    assert list(interior_orders(3, 0, 1)) == [(1, 0)]
    points = angles(10, 30, (-5, 40))
    assert len(points) == len(set(points))
    assert all(-5 <= x <= 40 and x not in (10, 30) for x in points)
    assert pattern([0, 0], [1, 0], [(2, 10), (1, 1), (2, 0)]) == (2, "park")
    with pytest.raises(ValueError):
        pattern([0], [1], [(1, 2)]*4)


@pytest.mark.parametrize("seed,kind", [(22200048, "same_axis"), (22250013, "two_axes")])
def test_two_extra_commands_native_replay(seed, kind):
    item = scene(seed)
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    q = arm.data.qpos.copy()
    row = solve(item, NativeArc(arm), native_model(item["robot"], item["scene"]), 3000)
    assert row["status"] == "verified" and row["audit"]["error_mm"] <= 1
    assert row["extra"] == 2 and row["pattern"] == kind
    assert all(a[0] != b[0] for a, b in zip(row["path"], row["path"][1:]))
    assert arm.meter is None
    np.testing.assert_array_equal(arm.data.qpos, q)
    plain = measure(item, row["target"], ExactOnly, 2000)
    pruned = measure(item, row["target"], DoubleBridge, 2000)
    assert plain["attempts"] == pruned["attempts"]
    assert plain["path"] == pruned["path"] == row["path"]


def test_expired_refinement_keeps_valid_incumbent(monkeypatch):
    def interrupt_after_save(self, s, b, j, k, x, y, path):
        self.p.accept(self.p.forward[s]+path+self.p.backward[b])
        raise Exhausted("time")

    monkeypatch.setattr(DoubleBridge, "improve", interrupt_after_save)
    item = scene(22250013)
    arm = placed(item["robot"], item["scene"], item["fixed_target"])
    arm.meter = Budget(ms=3000)
    p = MultiSplit(NativeArc(arm), item["fixed_target"])
    assert p.run() and p.stop == "double"
    assert p.first_ms <= arm.meter.ms == 3000
    assert not p.count_min


def test_no_double_when_direct():
    item = scene(22000005)
    arm = placed(item["robot"], item["scene"])
    arm.meter = Budget(ms=1000)
    p = MultiSplit(NativeArc(arm), arm.degrees)
    assert p.run() == [] and p.stop == "direct"
    assert p.double is None and p.meter.ms == 1000


def test_active_projection_and_numerical_exclusion():
    item = scene(22200048)
    arm = placed(item["robot"], item["scene"])
    goal = arm.degrees.copy()
    goal[[0, 3]] += 1
    view = ActiveAxes(NativeArc(arm), goal)
    q = view.expand([.2, .3])
    np.testing.assert_allclose(q[[0, 3]], [.2, .3])
    np.testing.assert_array_equal(q[[1, 2, 4, 5]], arm.data.qpos[[1, 2, 4, 5]])
    target = json.loads((DATA/"audit.json").read_text())["22200048"]["target"]
    result = audit(item, target)
    assert result["excluded"] and len(result["active_joints"]) == 5
    assert len(result["leaf_counts"]) == 5 and not result["unresolved"]


def test_unknown_does_not_create_a_contact_barrier():
    results = iter([SimpleNamespace(status="unknown", free=False),
                    SimpleNamespace(status="free", free=True)])
    item = scene(22250013)
    arm = placed(item["robot"], item["scene"], item["fixed_target"])
    arm.meter = Budget(ms=1000)
    p = MultiSplit(NativeArc(arm), item["fixed_target"])
    d = DoubleBridge(p)
    d.arc.check = lambda *args: next(results)
    assert not d.edge(np.zeros(6), 0, 1.)
    assert d.edge(np.zeros(6), 0, 2.) and not d.barriers


def test_development_archive():
    with ZipFile(DATA/"logs.zip") as z:
        runs, _ = read_runs(z)
    summary = json.loads((DATA/"summary.json").read_text())
    assert analyze(runs) == summary
    audits = json.loads((DATA/"audit.json").read_text())
    assert set(audits) == set(summary["doubles"])
    for key, entry in audits.items():
        if entry["excluded"]:
            assert not entry["unresolved"]
        else:
            assert entry["warm_4000ms"]["target"] == entry["target"]
    bad = next(r for r in runs[0] if r["results"]["multi"].get("extra") == 2)
    bad["results"]["multi"]["extra"] = 1
    with pytest.raises(ValueError, match="split count"):
        check_trial([bad], [scene(bad["seed"])])
