import json

import mujoco as mj
import numpy as np
import pytest

from arm7.audit12 import fingerprint, records
from arm7.audit175 import check_path
from arm7.native17 import native_model
from arm7.native_arc175 import NativeArc
from arm7.phase175 import evaluate
from arm7.sets17 import DATA as PREVIOUS
from arm7.sets175 import COUNTS, DATA, ROBOTS, generate, placed


CASES = {r["seed"]: r for r in records(DATA/"dev.jsonl")}
SEEDS = (22050014, 22150003, 22250002)


def build(seed):
    item = CASES[seed]
    return NativeArc(placed(item["robot"], item["scene"], item.get("fixed_target")))


@pytest.mark.parametrize("name", ROBOTS)
def test_native_groups(name):
    for g, count in COUNTS.items():
        items = [r for r in CASES.values() if r["robot"] == name and r["group"] == g]
        assert len(items) == count
        assert all(("fixed_target" in item) == (g == "blocked") for item in items)
        first = generate(name, g, 1)[0]
        assert first["seed"] == items[0]["seed"]
        np.testing.assert_allclose(first["scene"]["goal"], items[0]["scene"]["goal"])


@pytest.mark.parametrize("seed", SEEDS)
def test_pairs_and_interval_partition(seed):
    arc = build(seed)
    m = arc.m
    assert len(arc.pairs) == {22050014: 76, 22150003: 606, 22250002: 66}[seed]
    for i, j in arc.pairs:
        u, v = sorted(map(int, m.geom_bodyid[[i, j]]))
        assert (u << 16) | v not in m.exclude_signature
        assert arc.owner[i] > arc.owner[j]
    q = arc.arm.data.qpos.copy()
    cells = arc.intervals(q, 1)
    assert cells[0].lo == arc.arm.limits[0, 0]
    assert cells[-1].hi == arc.arm.limits[0, 1]
    assert all(a.hi == b.lo for a, b in zip(cells, cells[1:]))
    assert {c.status for c in cells} == {"free", "blocked", "unknown"}
    d = mj.MjData(m)
    d.qpos[:] = q
    for cell in cells:
        if cell.status == "unknown":
            continue
        for x in np.linspace(cell.lo, cell.hi, 103)[1:-1]:
            d.qpos[0] = np.deg2rad(x)
            mj.mj_fwdPosition(m, d)
            assert bool(d.ncon) == (cell.status == "blocked")
    np.testing.assert_array_equal(arc.arm.data.qpos, q)


@pytest.mark.parametrize("seed", SEEDS)
def test_warm_path_on_native_geometry(seed):
    item = CASES[seed]
    arc = build(seed)
    reference = native_model(item["robot"], item["scene"])
    assert evaluate(item, "dfs", arc, reference, 5000)["status"] == "no_plan"
    result = evaluate(item, "warm", arc, reference, 5000)
    assert result["audit"]["status"] == "pass"
    assert len(result["path"]) == arc.m.nq+1 and result["attempts"] == 0
    assert result["move"]["insert"] > 1
    arc.arm.execute(result["path"])
    np.testing.assert_allclose(arc.arm.degrees, item["fixed_target"], atol=1e-9)


@pytest.mark.parametrize("seed", SEEDS)
def test_swept_projection_bounds_for_all_downstream_solids(seed):
    arc = build(seed)
    rng = np.random.default_rng(seed)
    d, m = arc.d, arc.m
    for j in range(m.nq):
        d.qpos[:] = arc.arm.data.qpos
        lo, hi = m.jnt_range[j]
        d.qpos[j] = (lo+hi)/2
        mj.mj_forward(m, d)
        arc.origin, arc.axis = d.xanchor[j].tolist(), d.xaxis[j].tolist()
        n = rng.normal(size=3)
        n /= np.linalg.norm(n)
        h = (hi-lo)/2
        bounds = {g: arc._lower(g, n, np.cos(h), np.sin(h), True)
                  for g, k in enumerate(arc.owner) if k >= j}
        for x in np.linspace(lo, hi, 37):
            d.qpos[j] = x
            mj.mj_forward(m, d)
            for g, lower in bounds.items():
                assert lower <= arc._lower(g, n, 1., 0., False)+1e-10


def test_ur5e_tunneling_regressions():
    items = {r["seed"]: r for r in records(PREVIOUS/"dev.jsonl")}
    results = {r["seed"]: r for r in records(PREVIOUS/"native_episodes.jsonl")}
    for seed, method in [(21300015, "dfs"), (21300015, "fixed_any"), (21350044, "rrt")]:
        old = results[seed]["results"][method]
        assert old["status"] == "sweep"
        arc = NativeArc(placed("ur5e", items[seed]["scene"]))
        check = check_path(arc, old["path"])
        assert check["status"] == "contact"
        assert check["command"] == old["audit"]["command"]


def test_fail_closed_and_model_guards():
    arc = build(22150003)
    q = arc.arm.data.qpos.copy()
    arc.max_nodes = 1
    assert arc.check(q, 1, 160.).status == "unknown"
    assert arc.unknown == 1
    with pytest.raises(ValueError):
        arc.check(q[:-1], 1, 0.)
    arc.m.geom_margin[1] = .001
    with pytest.raises(ValueError):
        NativeArc(arc.arm)


def test_archived_replay_and_trials():
    challenge = json.loads((DATA/"challenge.json").read_text())
    assert sum(sum(c.values()) for c in challenge.values()) == 960
    assert all("free" not in c for k, c in challenge.items() if not k.endswith("/pass"))
    for i in (1, 2, 3):
        trial = json.loads((DATA/f"trial{i}.json").read_text())
        assert trial["sha256"] == fingerprint(DATA/"dev.jsonl")
        assert trial["repeat"] == i
