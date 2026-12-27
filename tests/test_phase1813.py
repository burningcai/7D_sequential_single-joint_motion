import json

import numpy as np
import pytest

from arm7.audit12 import records
from arm7.pareto1813 import box_time
from arm7.phase1813 import DATA, DEFAULT, jobs, placed, solve
from arm7.replay1813 import check_clock
from arm7.report1813 import analyze, fastest, read, shortest
from arm7.timing1813 import Profile, envelope, frontier, motion


@pytest.mark.parametrize("end,seconds", [(0, 0.), (9, 2*np.sqrt(9/360)), (-22.5, .5), (90, 1.25)])
def test_motion_profile(end, seconds):
    m = motion(0., end, 90., 360.)
    assert m.duration == pytest.approx(seconds)
    assert m.sample(0.) == (0., 0.)
    assert m.sample(m.duration) == (end, 0.)
    t = np.linspace(0., seconds, 201)
    q, v = np.array([m.sample(x) for x in t]).T
    assert min(np.sign(end)*np.diff(q)) >= -1e-10
    assert max(abs(v)) <= 90.+1e-10
    assert np.all(abs(np.diff(v)) <= 360.*np.diff(t)+1e-9)
    np.testing.assert_allclose(q+q[::-1], end, atol=1e-10)


def test_absolute_repeated_joints_dwell_and_limits():
    p = Profile((10., 20.), (100., 100.), .05)
    path = [(1, 5.), (1, 15.), (2, -20.), (1, 5.)]
    result = p.cost([5., 0.], path)
    assert result == pytest.approx(dict(commands=3, rotation_deg=40., motion_s=3.4, total_s=3.55))
    assert p.cost([5., 0.], [])["total_s"] == 0.
    assert DEFAULT.cost([-170.], [(1, 170.)])["rotation_deg"] == 340.
    for bad in (Profile(0.), Profile(acceleration=np.inf), Profile(delay=-.1), Profile((1.,))):
        with pytest.raises(ValueError):
            bad.cost([0., 0.], path)
    for cmd in [(0, 2.), (3, 0.), (True, 0.), (1, np.nan)]:
        with pytest.raises(ValueError):
            p.cost([0., 0.], [cmd])


def test_lower_bound_includes_repeat_and_reversal():
    p = Profile((32., 90.), (260., 300.), .1)
    box = ((20., 50.), (-30., -10.))
    lb = box_time([0., 0.], (0, 1), box, p.limits(2))
    for temp in [-90., 10., 50., 100.]:
        for end in (20., 30., 50.):
            path = [(1, temp), (2, -10.), (1, end)]
            assert lb <= p.cost([0., 0.], path)["motion_s"]+1e-12


def test_unsupported_pareto_point_and_ties():
    plans = [dict(commands=n, motion_s=t, rotation_deg=l)
             for n, t, l in ((3, 4., 180.), (4, 3.5, 140.), (5, 2., 130.),
                             (5, 2.5, 131.), (3, 4., 180.))]
    assert frontier(plans) == plans[:3]
    assert envelope(plans) == [dict(index=2, from_s=0.), dict(index=0, from_s=1.)]
    assert envelope([]) == []


def test_clock_has_at_most_one_moving_joint_and_exact_stops():
    job = next(j for j in jobs() if j[1]["seed"] == 22200044)
    item = job[1]
    profile = Profile(delay=.020)
    row = solve(job, profile)
    assert [row["frontier"][s["index"]]["commands"] for s in row["envelope"]] == [5, 4, 3]
    plan = fastest(row["frontier"])
    assert plan["commands"] == 4
    arm = placed(item["robot"], item["scene"])
    last = arm.data.qpos.copy()
    moving = []

    def record(j, data):
        inactive = np.arange(len(last)) != j-1
        assert not data.qvel[inactive].any()
        assert (last[inactive] == data.qpos[inactive]).all()
        if not moving or j != moving[-1]:
            assert not data.qvel.any()
            moving.append(j)
        last[:] = data.qpos

    check_clock(arm, plan, profile, record)
    assert moving == [j for j, _ in plan["path"]]


def test_continuous_bound_against_previous():
    job = next(j for j in jobs() if j[1]["seed"] == 22200001)
    r = solve(job)
    assert shortest(r["frontier"])["commands"] == 3
    assert fastest(r["frontier"])["commands"] == 4
    assert r["bound"]["lower_motion_s"]+3*DEFAULT.delay > r["initial"][0]["total_s"]+4.


def test_portfolio_and_replay_archive():
    rows = read()
    summary = analyze(rows)
    assert summary == json.loads((DATA/"summary.json").read_text())
    assert summary["subset"]["n"] == summary["subset"]["three_witness"]+summary["subset"]["four_bound"]
    for r, audit in zip(rows, records(DATA/"replay.jsonl"), strict=True):
        unique = {}
        for p in r["initial"]+r["frontier"]:
            unique.setdefault(tuple(map(tuple, p["path"])), p)
        assert audit["seed"] == r["seed"]
        for p, check in zip(unique.values(), audit["checks"], strict=True):
            assert check["source"] == p["source"]
            assert check["simulated_s"] == pytest.approx(p["total_s"], abs=1e-8)
            assert check["error_mm"] == pytest.approx(p["error_mm"], abs=1e-7)
        if not unique:
            continue
        plans = r["frontier"]
        for delay in (0., .01, .05, .25, 1., 5.):
            i = max((v for v in r["envelope"] if v["from_s"] <= delay), key=lambda v: v["from_s"])
            def cost(p):
                return p["motion_s"]+delay*p["commands"]
            assert cost(plans[i["index"]]) == pytest.approx(min(map(cost, unique.values())))
