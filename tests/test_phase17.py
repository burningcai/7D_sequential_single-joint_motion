import json

import mujoco as mj
import numpy as np
import pytest

from arm7.audit12 import Verifier, fingerprint, records
from arm7.ik import IKSolver
from arm7.intervals import ArcChecker
from arm7.native17 import native_model, replay
from arm7.phase17 import evaluate, models
from arm7.plan17 import trial
from arm7.robots17 import NAMES, ROBOTS, audit_fk, robot_scene
from arm7.sets17 import COUNTS, DATA, generate


ROWS = records(DATA/"dev.jsonl")


@pytest.mark.parametrize("name", ROBOTS)
def test_source_kinematics_and_collision_models(name):
    assert audit_fk(name, 25)["max_position_m"] < 1e-10
    item = next(r for r in ROWS if r["robot"] == name)
    source = native_model(name, item["scene"])
    planning = native_model(name, item["scene"], controller=True)
    proxy = robot_scene(name).arm
    assert source.ngeom == {"iiwa": 51, "panda": 15, "ur5e": 14}[name]
    assert source.nexclude == planning.nexclude
    assert source.nmesh == (10 if name == "panda" else 0)
    np.testing.assert_allclose(proxy.model.jnt_range, planning.jnt_range)
    np.testing.assert_array_equal(source.geom_type, planning.geom_type)
    np.testing.assert_allclose(source.geom_size, planning.geom_size)
    a, b = mj.MjData(source), mj.MjData(planning)
    for q in (item["scene"]["angles"], proxy.home):
        for d, m in [(a, source), (b, planning)]:
            d.qpos[:] = np.deg2rad(q)
            mj.mj_forward(m, d)
        np.testing.assert_allclose(a.geom_xpos, b.geom_xpos, atol=1e-12)
        assert a.ncon == b.ncon


@pytest.mark.parametrize("name", NAMES)
def test_disjoint_suites_and_order_screening(name):
    assert len({r["seed"] for r in ROWS}) == len(ROWS)
    for g, count in COUNTS.items():
        items = [r for r in ROWS if r["robot"] == name and r["group"] == g]
        assert len(items) == count
        assert all(("fixed_target" in item) == (g == "blocked") for item in items)
        assert generate(name, g, 1) == items[:1]
    assert evaluate(items[0], "dfs", 10000)["status"] == "no_plan"


def test_nonzero_limit_and_six_axis_validation():
    scene = robot_scene("panda")
    arm = scene.arm
    assert arm.limits[3, 1] < 0
    with pytest.raises(ValueError):
        arm.reset(np.zeros(7))
    arm.reset()
    scene.place(arm.home, arm.tcp, [dict(kind="sphere", center=[1., 1., 1.], size=[.04])])
    cells = ArcChecker(scene).intervals(arm.data.qpos, 4)
    assert cells[0].lo == arm.limits[3, 0]
    assert cells[-1].hi == arm.limits[3, 1]
    scene = robot_scene("ur5e")
    with pytest.raises(ValueError):
        scene.arm.execute([(7, 0.)])
    with pytest.raises(ValueError):
        IKSolver(scene.arm).order(np.zeros(7))
    item = next(r for r in ROWS if r["robot"] == "ur5e")
    with pytest.raises(ValueError):
        Verifier(scene).replay(item["scene"], [(7, 0.)])


def test_ur5e_mid_sequence_replay():
    item = next(r for r in ROWS if r["seed"] == 21350011)
    r = evaluate(item, "warm", 10000)
    assert r["certified"] and r["endpoint"] and r["audit"]["success"]
    assert r["attempts"] == 0 and len(r["path"]) == 7
    assert r["move"]["insert"] > 1
    layout = item["scene"]
    assert replay(native_model("ur5e", layout), layout, r)["status"] == "pass"
    arm = models("ur5e")[0].arm
    arm.execute(r["path"])
    np.testing.assert_allclose(arm.degrees, item["fixed_target"], atol=1e-8)


def test_native_replay_rejects_proxy_false_positive():
    item = next(r for r in ROWS if r["seed"] == 21150000)
    r = evaluate(item, "warm", 10000)
    assert r["status"] == "verified"
    layout = item["scene"]
    assert replay(native_model("panda", layout), layout, r)["status"] in {"start", "end", "sweep"}


def test_native_replanning_separates_invalid_starts_and_rechecks_paths():
    bad = next(r for r in ROWS if r["seed"] == 21150000)
    assert trial(bad, 10000)["invalid"] == "start"
    good = next(r for r in ROWS if r["seed"] == 21350011)
    results = trial(good, 2000)["results"]
    assert results["dfs"]["status"] == "no_plan"
    for method in ("fixed_any", "rrt"):
        assert results[method]["audit"]["status"] == "pass"
        assert results[method]["target"] == good["fixed_target"]


def test_frozen_trial_hash_and_native_counts():
    trial = json.loads((DATA/"trial1.json").read_text(encoding="utf8"))
    assert fingerprint(DATA/"dev.jsonl") == trial["sha256"]
    native = json.loads((DATA/"native.json").read_text(encoding="utf8"))
    assert fingerprint(DATA/"episodes.jsonl") == native["log_sha256"]
    for name in ROBOTS:
        for k, counts in native["counts"][name].items():
            assert sum(counts.values()) == sum(s["methods"][k]["verified"]
                                               for s in trial["results"][name].values())
