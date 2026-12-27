import copy
from itertools import combinations
import json
from zipfile import ZipFile

import mujoco as mj
import numpy as np
import pytest

from arm7.baselines import Exhausted
from arm7.phase1811 import DATA, CachedArc, dev, placed
from arm7.replay1811 import reverse_check, select
from arm7.report1811 import analyze, read, verify
from arm7.sparse1811 import SubsetIK, plan, small_supports


def scene(seed):
    item = next(r for r in dev() if r["seed"] == seed)
    return placed(item["robot"], item["scene"])


@pytest.mark.parametrize("seed", [22000001, 22100001, 22200001])
def test_never_exclude_constructed_targets(seed):
    arm = scene(seed)
    d = mj.MjData(arm.model)
    start = arm.data.qpos.copy()
    rng = np.random.default_rng(seed)
    # All pairs, including a terminal axis through the TCP. Include goals
    # perturbed almost to the tolerance boundary. Collision is irrelevant here.
    for size in (1, 2):
        for mask in combinations(range(start.size), size):
            d.qpos[:] = start
            ids = list(mask)
            d.qpos[ids] = rng.uniform(*arm.model.jnt_range[ids].T)
            mj.mj_fwdPosition(arm.model, d)
            goal = d.site("tcp").xpos.copy()
            direction = rng.normal(size=3)
            arm.reset(goal=goal+.000999*direction/np.linalg.norm(direction))
            lb, candidates = small_supports(arm)
            assert lb <= size
            if lb > 0:
                assert mask in candidates
    arm.reset(goal=arm.tcp)
    assert small_supports(arm)[0] == 0
    assert plan(CachedArc(arm), seed)["path"] == ()


def test_mask_freezes_nonselected_axes_and_live_state():
    arm = scene(22000001)
    start = arm.degrees
    q = SubsetIK(arm).solve_mask((1, 2, 3), start)
    assert q is not None
    np.testing.assert_array_equal(q[[0, 4, 5, 6]], start[[0, 4, 5, 6]])
    np.testing.assert_array_equal(arm.degrees, start)
    lower, masks = small_supports(arm)
    assert lower == 3 and not masks
    assert reverse_check(arm, []) == 28


def test_deadline_cancel_and_fixed_target():
    arm = scene(22000001)
    arc = CachedArc(arm)
    for ms in (0, -1., float("inf"), float("nan")):
        with pytest.raises(ValueError):
            plan(arc, 1, ms=ms)
    assert plan(arc, 1, ms=1e-10)["path"] is None
    updates = []

    def cancel(e):
        updates.append(e.copy())
        e.clear()
        raise Exhausted("cancel")

    result = plan(arc, 22000001, ms=2000., on_update=cancel)
    assert result["events"] == updates and result["stop"] == "cancel"
    assert result["path"] == updates[0]["path"] and arm.meter is None
    fixed = plan(arc, 1, fixed_target=result["target"], ms=2000.)
    assert fixed["attempts"] == 0 and fixed["target"] == result["target"]


def test_archive_statistics_and_invalid_support():
    with ZipFile(DATA/"logs.zip") as z:
        scenes, trials, _ = read(z)
    assert analyze(trials) == json.loads((DATA/"summary.json").read_text())
    for scene_item, entry in zip(scenes["fresh"], trials["fresh"][0], strict=True):
        if entry["seed"] == 34000016:
            altered = copy.deepcopy(entry)
            altered["results"]["sparse"]["support"] = [1, 2]
            with pytest.raises(ValueError, match="support"):
                verify(scene_item, altered)
            altered = copy.deepcopy(entry)
            altered["lower"] = 4
            with pytest.raises(ValueError, match="geometric bound"):
                verify(scene_item, altered)
            break
    else:
        pytest.fail("Missing sparse detour example")


def test_two_command_and_detour_replays():
    _, _, two = select(34000009)
    assert two["lower"] == len(two["path"]) == 2
    _, _, detour = select(34000016)
    assert detour["extra"] == 1
    assert [j for j, _ in detour["path"]] == [2, 1, 2, 4]
