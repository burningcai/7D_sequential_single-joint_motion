import json
from itertools import combinations, permutations

import mujoco as mj
import numpy as np
import pytest

from arm7.audit1812 import CrossCheck, load
from arm7.phase1812 import DATA, NativeArc, placed, verify_path
from arm7.report1812 import analyze, select
from arm7.triples1812 import Geometry, Orders, inspect_cells, search


def scene(seed):
    item = select(seed)[0]
    return placed(item["robot"], item["scene"])


@pytest.mark.parametrize("seed", [34000016, 34100034, 34200054])
def test_rotations_and_conservative_enclosure(seed):
    arm = scene(seed)
    geo = Geometry(arm)
    rng = np.random.default_rng(seed)
    masks = np.array(list(combinations(range(arm.model.nq), 3)))
    q = rng.uniform(*geo.limits[masks].transpose(2, 0, 1))
    w = rng.uniform(.001, 12., q.shape)
    boxes = np.stack([q-w, q+w], axis=-1)
    pos, jac = geo.evaluate(masks, q)
    d = mj.MjData(arm.model)
    J = np.empty((3, arm.model.nv))
    for ids, point, p, j in zip(masks, q, pos, jac, strict=True):
        d.qpos[:] = arm.data.qpos
        d.qpos[ids] = np.deg2rad(point)
        mj.mj_fwdPosition(arm.model, d)
        mj.mj_jacSite(arm.model, d, J, None, arm.model.site("tcp").id)
        np.testing.assert_allclose(p, d.site("tcp").xpos, atol=1e-12)
        np.testing.assert_allclose(j, J[:, ids].T, atol=1e-12)
    bounds, _ = geo.bounds(masks, boxes)
    for _ in range(10):
        p, _ = geo.evaluate(masks, rng.uniform(q-w, q+w))
        assert np.all(bounds <= np.linalg.norm(p-arm.goal, axis=1)+1e-10)


def test_repeated_axis_and_arbitrary_order_are_not_lost():
    arm = scene(34000016)
    arc = NativeArc(arm)
    for repeat, targets in [(None, (0, 1, 2)), (1, (0, 1, 1))]:
        ids = tuple(sorted(set(targets)))
        for wanted in set(permutations(targets)):
            graph = Orders(arc, ids, repeat)
            graph.edge = lambda pose, j, dest, point, box: (
                frozenset() if j == wanted[sum(isinstance(s, int) for s in pose)
                                            + int(repeat is not None and pose[1] == 1)] else None)
            route = graph.route((10., 20., 30.), None, set(), set())
            assert tuple(j-1 for j, _ in route.path) == wanted
            if repeat is not None:
                assert [t for j, t in route.path if j == 2] == [30., 20.]


def test_budget_exhaustion_cannot_exclude():
    arm = scene(34000016)
    arc = NativeArc(arm)
    r = search(arc, max_boxes=1)
    assert r["lower"] == 1 and r["stages"]["1"]["stop"] == "box_limit"
    r = search(arc, max_cells=1)
    assert r["lower"] == 3 and r["stages"]["3"]["unresolved"] > 0
    with pytest.raises(ValueError):
        search(arc, width=0)


def test_unknown_transition_remains_possible(monkeypatch):
    arm = scene(34000016)
    arc = NativeArc(arm)
    geo = Geometry(arm)
    point = arm.degrees[:3]
    geo.goal = arm.tcp
    cells = [((0, 1, 2), tuple((x-.0001, x+.0001) for x in point))]
    monkeypatch.setattr(Orders, "edge", lambda *args: frozenset({0, 1, 2}))
    path, stats = inspect_cells(arc, geo, cells, max_cells=5, width=.002)
    assert path is None and stats["unresolved"] == 1 and stats["blocked"] == 0


def test_three_and_four_command_certificates():
    for seed, n in [(34000016, 4), (34000003, 4), (34200054, 4), (34200023, 3), (34000009, 2)]:
        item, _, event = select(seed)
        arm = placed(item["robot"], item["scene"])
        audit = CrossCheck(arm)
        result = search(NativeArc(arm), audit=audit)
        assert result["lower"] == n == event["upper"] == len(event["path"])
        assert audit.counts["positions"] > 0
        if seed == 34000003:
            assert len(result["stages"]["3"]["repeated"]) == 2
        verify_path(item, arm, event["path"])


def test_summary_and_previous_witnesses():
    summary = analyze(DATA)
    assert summary == json.loads((DATA/"summary.json").read_text())
    assert summary["all"]["four"] == summary["all"]["shorter"]+summary["all"]["four_tight"]
    for row in load(DATA):
        if row["previous"] is not None:
            assert row["lower"] <= row["previous"]
        if row["previous"] in (2, 3):
            assert row["witness"]["audit"]["status"] == "pass"
        if row["witness"]:
            assert row["witness"]["audit"]["error_mm"] <= 1.
