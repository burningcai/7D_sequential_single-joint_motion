import json
from types import SimpleNamespace
from zipfile import ZipFile

import numpy as np
import pytest

from arm7.guard1814 import Guard, guarded
from arm7.online1814 import CachedArc, motion_floor, patience, plan, ranked_masks
from arm7.phase1814 import CLOCK, DATA, groups, placed, trial
from arm7.replay1813 import check_clock
from arm7.report1814 import analyze, followup_summary, read, verify
from arm7.timing1813 import Profile


def test_budget_and_restoration():
    item = groups()["dev"][0]
    arm = placed(item["robot"], item["scene"])
    arc = CachedArc(arm)
    start = arm.degrees
    for method in ("adaptive", "full", "first", "fixed", "unranked"):
        r = plan(arc, item["seed"], ms=1e-8, policy=method)
        assert not r["events"] and arm.meter is None
        np.testing.assert_array_equal(arm.degrees, start)
    with pytest.raises(ValueError):
        plan(arc, 5, profile=Profile(speed=-1))
    assert arm.meter is None
    with pytest.raises(ValueError):
        plan(arc, 1, ms=0.)
    with pytest.raises(ValueError):
        trial(dict(item, fixed_target=start), 1)


def test_at_goal_and_heterogeneous_limits():
    item = groups()["dev"][0]
    arm = placed(item["robot"], item["scene"])
    arm.reset(goal=arm.tcp)
    r = plan(CachedArc(arm), 1, profile=Profile(speed=(80.,)*arm.model.nq))
    assert r["events"][0]["path"] == () and r["lower_s"] == 0
    assert r["events"][0]["total_s"] == 0.
    assert guarded(arm, 1)["path"] == ()


def test_guard_extension_is_not_retroactively_cancelled():
    g = Guard.__new__(Guard)
    g.key, g.floor, g.lower = 3., 1., 3
    g.profile, g.method, g.cap = CLOCK, "adaptive", 200.
    g.reference, g.renewals, g.extensions = None, 0, 0
    g.meter = SimpleNamespace(ms=200., elapsed=10.)
    g.events = [dict(ms=10.)]
    g.pending = [SimpleNamespace(priority=lambda: 1.)]
    g.deadline(10.)
    assert 10 < g.meter.ms < 110.
    g.extend()
    assert g.meter.ms == 110.
    g.key = 2.999
    g.deadline(90.)
    g.extend()
    assert g.meter.ms == 110. and g.renewals == 1
    assert patience(0.) == 8. and patience(10.) == 45.


def test_mask_ranking_and_motion_bound():
    for item in groups()["dev"][::64]:
        arm = placed(item["robot"], item["scene"])
        masks, terminal = ranked_masks(arm, [(0,), (0, 1)], CLOCK)
        n = arm.model.nq
        assert terminal and (0,) in masks and (0, 1) in masks
        assert len(set(masks)) == len(masks) == 2+2**n-1-n-n*(n-1)//2
        assert motion_floor(arm, CLOCK) > 0.
        start = arm.degrees
        profile = Profile(tuple(30.+j*10 for j in range(n)), 360.)
        # Construct a reachable FK target with repeated, nonmonotone joint motion.
        path = [(2, start[1]+2), (1, start[0]+5), (2, start[1]-1)]
        end = start.copy()
        for j, t in path:
            end[j-1] = t
        import mujoco as mj
        d = mj.MjData(arm.model)
        d.qpos[:] = np.deg2rad(end)
        mj.mj_fwdPosition(arm.model, d)
        arm.data.mocap_pos[arm._goal] = d.site("tcp").xpos
        assert motion_floor(arm, profile) <= profile.cost(start, path)["motion_s"]


@pytest.mark.parametrize("followup", [False, True])
def test_verified_repeated_portfolio(followup):
    folder = DATA/"guard" if followup else DATA
    with ZipFile(folder/"logs.zip") as z:
        cohorts, _ = read(z, followup)
    summary = (followup_summary if followup else analyze)(cohorts)
    assert summary == json.loads((folder/"summary.json").read_text())
    assert all(m["last_after_cap"] == 0 for m in summary["all"]["methods"].values())
    item, rows = next(iter(cohorts.values()))[0]
    result = rows[0]["results"]["guard" if followup else "adaptive"]
    arm = placed(item["robot"], item["scene"])
    check_clock(arm, result, CLOCK)
    result["combined_s"] += .01
    with pytest.raises(ValueError):
        verify(item, rows[0], 1, tuple(rows[0]["results"]))
