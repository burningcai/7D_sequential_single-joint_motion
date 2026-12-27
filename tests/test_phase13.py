import math

import mujoco as mj
import numpy as np
import pytest

from arm7.audit12 import DATA, DEV, Verifier, records
from arm7.baselines import Budget, Exhausted, plan
from arm7.compare13 import coalesce
from arm7.env import ReachEnv
from arm7.intervals import ArcChecker, arc_min, reachable
from arm7.scene import Scene, make_arm


def test_merge_only_monotone_subdivisions():
    path = [(1, 10), (1, 20), (1, 20), (1, 15), (1, 5), (2, 7), (1, 1)]
    assert coalesce([0]*7, path) == [(1, 20), (1, 5), (2, 7), (1, 1)]


@pytest.fixture(scope="module")
def history():
    return {r["seed"]: r for r in records(DEV)}


def placed(layout):
    scene = Scene(make_arm())
    scene.place(layout["angles"], layout["goal"], layout["obstacles"])
    return scene


def test_projected_arc_minimum():
    rng = np.random.default_rng(130)
    for _ in range(100):
        axis, n, p, origin = rng.normal(size=(4, 3))
        axis /= np.linalg.norm(axis)
        n /= np.linalg.norm(n)
        h = rng.uniform(0, np.pi)
        minimum = arc_min(p, origin, axis, n, math.cos(h), math.sin(h))
        t = np.linspace(-h, h, 4097)[:, None]
        v = p-origin
        rotations = (origin + v*np.cos(t) + np.cross(axis, v)*np.sin(t)
                     + axis*(axis@v)*(1-np.cos(t)))
        sampled = (rotations@n).min()
        assert -1e-12 <= sampled-minimum <= 3e-6


def test_history_replay_matches_independent_contacts(history):
    scene = Scene(make_arm())
    checker = ArcChecker(scene)
    hits = {}
    for seed, item in history.items():
        layout = item["scene"]
        scene.place(layout["angles"], layout["goal"], layout["obstacles"])
        q = scene.arm.data.qpos.copy()
        for i, (joint, target) in enumerate(item["commands"], 1):
            result = checker.check(q, joint, target)
            if not result.free:
                hits[seed] = (i, joint)
                break
            q[joint-1] = math.radians(target)
    assert hits == {11000170: (6, 1), 12000108: (4, 2), 12000234: (4, 1),
                    12000238: (3, 1), 12000275: (5, 4)}


def test_disconnected_and_budget(history):
    item = history[11000170]
    scene = placed(item["scene"])
    arm = scene.arm
    arm.execute(item["commands"][:5])
    q = arm.data.qpos.copy()
    tcp = arm.tcp
    j, target = item["commands"][5]
    checker = ArcChecker(scene)
    cells = checker.intervals(q, j)
    assert [c.status for c in cells] == ["free", "unknown", "blocked", "unknown", "free"]
    assert all(a.hi == b.lo for a, b in zip(cells, cells[1:]))
    assert (cells[0].lo, cells[-1].hi) == tuple(arm.limits[j-1])
    assert reachable(cells, arm.degrees[j-1]) == cells[0]
    assert reachable(cells, target) == cells[-1]
    assert reachable(cells, 18.95) is None
    assert not checker.can_execute_from(q, j, target)
    rev = q.copy()
    rev[j-1] = math.radians(target)
    assert not checker.can_execute_from(rev, j, arm.degrees[j-1])
    assert ArcChecker(scene, max_nodes=1).check(q, j, target).status == "unknown"
    arm.meter = Budget(checks=1)
    with pytest.raises(Exhausted):
        checker.check(q, j, target)
    np.testing.assert_array_equal(arm.data.qpos, q)
    np.testing.assert_array_equal(arm.tcp, tcp)


def grazing(slack):
    return dict(angles=[-.0044]+[0.]*6, goal=[.93, 0., .3],
                obstacles=[dict(kind="sphere", center=[.998+slack, 0., .3], size=[.045])])


def test_subsample_grazing():
    layout = grazing(-2e-8)
    path = [(1, .0044)]
    v = Verifier()
    assert v.replay(layout, path, .009)["success"]
    assert v.replay(layout, path, .001)["hit"]
    scene = placed(layout)
    edge = ArcChecker(scene).check(scene.arm.data.qpos, *path[0])
    assert edge.status == "contact" and edge.angle == 0.


def test_near_tangent_and_margin():
    scene = placed(grazing(1e-9))
    checker = ArcChecker(scene)
    assert checker.check(scene.arm.data.qpos, 1, .0044).status == "unknown"
    layout = grazing(.0005)
    scene.place(layout["angles"], layout["goal"], layout["obstacles"])
    assert checker.check(scene.arm.data.qpos, 1, .0044).free
    assert ArcChecker(scene, margin=.001).check(scene.arm.data.qpos, 1, .0044).status == "blocked"


@pytest.mark.parametrize("group", ["standard", "hard", "dense", "narrow"])
def test_all_axes_against_contact_engine(group):
    scene = placed(records(DATA/(group+".jsonl"))[0]["scene"])
    arm = scene.arm
    probe = mj.MjData(arm.model)
    probe.mocap_pos[:] = arm.data.mocap_pos
    checker = ArcChecker(scene)
    for j in range(7):
        cells = checker.intervals(arm.data.qpos, j+1)
        probe.qpos[:] = arm.data.qpos
        for cell in cells:
            if cell.status == "unknown":
                continue
            for angle in np.linspace(cell.lo, cell.hi, 257):
                probe.qpos[j] = math.radians(angle)
                mj.mj_fwdPosition(arm.model, probe)
                assert bool(probe.ncon) == (cell.status == "blocked")


@pytest.mark.parametrize("method", ["ik8", "rrt", "detour"])
def test_planner_integration(method):
    row = records(DATA/"dense.jsonl")[0]
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=row["scene"])
    env.arm.meter = Budget(checks=30000)
    checker = ArcChecker(env.scene)
    path = plan(env, method, row["seed"], edge_check=checker.can_execute_from)
    assert checker.nodes > 0
    assert Verifier().replay(row["scene"], path)["success"]


def test_bad_inputs_and_unexpected_geometry():
    scene = placed(grazing(.0005))
    arm = scene.arm
    checker = ArcChecker(scene)
    for kwargs in [dict(resolution=0.), dict(margin=-1.), dict(max_nodes=0)]:
        with pytest.raises(ValueError):
            ArcChecker(scene, **kwargs)
    for j, t in [(1, float("nan")), (7, -180), (0, 0)]:
        with pytest.raises(ValueError):
            checker.check(arm.data.qpos, j, t)
    with pytest.raises(ValueError):
        checker.check(np.full(7, np.nan), 1, 0.)
    arm.data.mocap_pos[arm.model.body("obstacle").mocapid[0]] = [.4, .4, .4]
    with pytest.raises(ValueError):
        checker.check(arm.data.qpos, 1, 0.)
