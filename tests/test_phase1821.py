from collections import Counter
import json

import pytest

from arm7 import phase1821 as paper


def test_frozen_files_and_development_only():
    digest = paper.verify()
    smoke = json.loads((paper.ROOT/"smoke.json").read_text(encoding="utf8"))
    assert smoke["lock"] == digest
    assert {(r["robot"], r["group"]) for r in smoke["development"]} == {
        (name, group) for name in paper.ROBOTS for group in paper.COUNTS}
    assert all(r["seed"] < paper.BASE for r in smoke["development"])
    assert sum(len(r["verified"])*r["rounds"] for r in smoke["development"]) == 48
    assert all(r["audit"]["positions"] > 0 for r in smoke["development"]
               if r["group"] == "position")


def test_reject_changed_settings_and_protocol(tmp_path):
    data = json.loads(paper.LOCK.read_text(encoding="utf8"))
    data["settings"]["budget_ms"] = 201
    data["files"][paper.PROTOCOL.as_posix()] = "changed"
    path = tmp_path/"lock.json"
    path.write_text(json.dumps(data), encoding="utf8")
    with pytest.raises(ValueError, match="settings.*phase1821.md"):
        paper.verify(path)


def test_schedule_and_isolation():
    total = 0
    for name in paper.ROBOTS:
        for group, size in paper.COUNTS.items():
            methods = paper.METHODS[group]
            for repeat in paper.REPEATS:
                rows = paper.orders(name, group, repeat)
                assert rows == paper.orders(name, group, repeat)
                assert len(rows) == size
                assert all(set(r) == set(methods) for r in rows)
                for column in zip(*rows):
                    assert Counter(column) == {m: size//len(methods) for m in methods}
                total += size*len(methods)
    assert total == 6912
    with pytest.raises(ValueError):
        paper.trial(dict(group="position", fixed_target=[0]), 1, paper.METHODS["position"])
    with pytest.raises(ValueError):
        paper.trial(dict(group="blocked"), 1, paper.METHODS["position"])


def test_manifest_validation_uses_only_synthetic_records():
    rows = []
    for robot in paper.ROBOTS:
        for group, count in paper.COUNTS.items():
            for i in range(count):
                seed = paper.first_seed(robot, group)+i
                row = dict(seed=seed, robot=robot, group=group,
                           scene=dict(angles=[seed], obstacles=[None]*4))
                if group == "blocked":
                    row["fixed_target"] = [1]
                rows.append(row)
    paper.check_scenes(rows)
    with pytest.raises(ValueError):
        paper.check_scenes(rows[:-1])
    with pytest.raises(ValueError):
        paper.check_scenes([dict(rows[0], fixed_target=[1]), *rows[1:]])
    with pytest.raises(ValueError):
        paper.check_scenes([dict(rows[0], scene=rows[1]["scene"]), *rows[1:]])


def test_common_witness_pool_and_unresolved_bounds():
    new_path = paper.evidence(3, 3, 4, 3)
    assert new_path["geometric_tight"] and new_path["tight"] and not new_path["online_tight"]
    exclusion = paper.evidence(3, 4, 4, None)
    assert not exclusion["geometric_tight"] and exclusion["tight"]
    assert not paper.evidence(3, 4, 5, None)["tight"]
    assert not paper.evidence(3, 4, None, None)["tight"]
    with pytest.raises(ValueError, match="excludes"):
        paper.evidence(2, 4, 3, None)
    with pytest.raises(ValueError):
        paper.evidence(2, 3, 4, 4)


def test_primary_effects_and_missing_repeats():
    def hit(n):
        return dict(status="verified", path=[None]*n, ms=50, first_ms=10,
                    audit=dict(commands=n, rotation_deg=300))
    trials = [[dict(seed=1, robot="panda", group="position", lower=3, repeat=i, budget=200,
                    results={m: hit(4 if m == "sparse" else 5) for m in paper.METHODS["position"]})]
              for i in paper.REPEATS]
    audit = dict(seed=1, robot="panda", audit=dict(seed=1), witness=None,
                 search=dict(lower=4), bounds=paper.evidence(3, 4, 4, None))
    stats = paper.primary(trials, [audit])
    assert stats["n"] == 1 and stats["tight_gain_pp"]["delta"] == 100
    assert stats["sparse_vs_guard64"]["commands"]["delta"] == -1
    with pytest.raises(ValueError):
        paper.primary(trials[:-1], [audit])
    with pytest.raises(ValueError):
        paper.primary(trials[::-1], [audit])
    with pytest.raises(ValueError):
        paper.primary(trials, [dict(audit, bounds=paper.evidence(3, 4, 5, None))])
