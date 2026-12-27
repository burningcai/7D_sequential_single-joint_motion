import json
import numpy as np
import pytest

from arm7.audit12 import DATA, DEV, Verifier, fingerprint, records
from arm7.baselines import Budget, Exhausted, astar, connect, detour, plan
from arm7.env import ReachEnv
from arm7.ik import IKSolver
from arm7 import pose12
from arm7.compare12 import compare
from arm7.sets12 import generate

LEAKS = {11000170: 1, 12000108: 2, 12000234: 1, 12000238: 1, 12000275: 4}


@pytest.fixture(scope="module")
def dev():
    return {r["seed"]: r for r in records(DEV)}


def test_frozen_cohorts(dev):
    manifest = json.loads((DATA/"manifest.json").read_text())
    assert len(dev) == 800 and manifest["dev"] == fingerprint(DEV)
    for name in ("standard", "hard"):
        assert manifest[name]["sha256"] == fingerprint(DATA/(name+".jsonl"))
    hard = records(DATA/"hard.jsonl")
    assert sum(r["reason"] == "order" for r in hard) == 78
    assert {r["seed"] for r in hard} == {s for s, r in dev.items() if not r["multi8"]}
    assert next(generate(manifest["standard_seed"], 1)) == records(DATA/"standard.jsonl")[0]


@pytest.mark.parametrize("seed", LEAKS)
def test_independent_replay_and_repair(dev, seed):
    case = dev[seed]
    scene, commands = case["scene"], case["commands"]
    v = Verifier()
    assert v.replay(scene, commands, .9)["success"]
    for step in (.09, .009):
        audit = v.replay(scene, commands, step)
        assert audit["hit"]["joint"] == LEAKS[seed] and not audit["success"]
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=scene)
    env.arm.model.opt.timestep = .001
    repaired, attempt = IKSolver(env.arm).plan(seed, 32)
    assert attempt <= 8 and v.replay(scene, repaired)["success"]


def test_audit_does_not_depend_on_controller(dev, monkeypatch):
    r = dev[11000000]
    v = Verifier()
    for name in ("execute", "_samples", "can_execute_from", "check_position"):
        monkeypatch.setattr(v.scene.arm, name, lambda *args: pytest.fail("controller called"))
    assert v.replay(r["scene"], r["commands"])["success"]
    for bad in ([(0, 3)], [(2, float("nan"))], [(1, 10)]*33):
        with pytest.raises(ValueError):
            v.replay(r["scene"], bad)


def test_budget_enforced_in_ik_and_edges(dev):
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=dev[11000000]["scene"])
    arm = env.arm
    arm.meter = Budget(checks=2)
    with pytest.raises(Exhausted, match="checks"):
        plan(env, "ik8", 11000000)
    assert arm.meter.checks == 2
    arm.meter = Budget(ms=0)
    with pytest.raises(Exhausted, match="time"):
        arm.can_execute(1, 30)


@pytest.mark.parametrize("algorithm", ["astar", "rrt"])
def test_coordinate_planners_replay(algorithm):
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(seed=123)
    arm = env.arm
    q = arm.degrees.copy()
    target = q.copy()
    target[0] += .2
    target[2] += .1
    arm.meter = Budget(checks=10000)
    path = astar(arm, target) if algorithm == "astar" else connect(arm, target, np.random.default_rng(1))
    assert len(path) == 2 and arm.meter.nodes > 0
    np.testing.assert_array_equal(arm.degrees, q)
    arm.execute(path)
    np.testing.assert_allclose(arm.degrees, target)


def test_detour_restores_after_interruption(dev, monkeypatch):
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=dev[11000000]["scene"])
    arm = env.arm
    ik = IKSolver(arm)
    start, tcp = arm.degrees, arm.tcp

    def interrupt(target):
        assert np.count_nonzero(arm.degrees != start) == 1
        raise Exhausted("checks")

    monkeypatch.setattr(ik, "order", interrupt)
    with pytest.raises(Exhausted, match="checks"):
        detour(ik, start)
    np.testing.assert_array_equal(arm.degrees, start)
    np.testing.assert_allclose(arm.tcp, tcp)


def test_paired_pose():
    z90 = np.array([[0., -1., 0.], [1., 0., 0.], [0., 0., 1.]])
    np.testing.assert_allclose(pose12.rotvec(z90, np.eye(3)), [0., 0., np.pi/2])
    data = DATA/"poses.jsonl"
    assert fingerprint(data) == json.loads((DATA/"pose.json").read_text())["sha256"]
    case = records(data)[0]
    assert next(pose12.layouts(case["seed"], 1)) == case
    pose12.init()
    result = pose12.trial(case, True)
    assert result["audit"]["success"] and result["angle_deg"] <= 1.


@pytest.mark.parametrize("group", ["narrow", "dense"])
def test_challenge_witness(group):
    data = DATA/(group+".jsonl")
    assert fingerprint(data) == json.loads((DATA/"challenges.json").read_text())[group]["sha256"]
    verifier = Verifier()
    for row in records(data):
        assert verifier.replay(row["scene"], row["witness"], clearance=False)["success"]


def test_compare_excludes_unmatched_paths():
    def sample(name, n):
        audit = {key: n for key in ("commands", "rotation_deg", "motion_s", "switches",
                                    "clearance_mm", "error_mm")}
        return dict(method=name, status="verified" if n else "checks", budget="checks", audit=audit)

    rows = [dict(results=[sample("a", a), sample("b", b)]) for a, b in [(7, 9), (10, 0), (0, 0)]]
    report = compare(rows, "checks", "a", "b")
    assert report["both"] == report["neither"] == report["only_left"] == 1
    assert report["means"]["a"]["commands"] == 7
