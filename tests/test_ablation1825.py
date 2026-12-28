from copy import deepcopy
import json

import numpy as np
import pytest

from arm7.ablate1825 import AblatedGeometry, VARIANTS, run_search
from arm7.audit12 import records
from arm7.cover1825 import MAX_BOXES
from arm7.results1825 import load, snapshot, summary, verify_bb
from arm7.sets175 import placed
from arm7.study1825 import ROOT, OUT
from arm7.wordbb1825 import strings


def scene(seed):
    return next(i for i in records(ROOT/"scenes.jsonl") if i["seed"] == seed)


@pytest.mark.parametrize("n", [6, 7])
def test_word_roots_cover_each_reduced_chronology_once(n):
    for k in range(1, 5):
        seen = set()
        for group in strings(n, k).values():
            for word, ids, last in group:
                assert word not in seen and all(i != j for i, j in zip(word, word[1:]))
                assert ids == sorted(set(word))
                assert all(word[t] == j and j not in word[t+1:] for j, t in zip(ids, last, strict=True))
                seen.add(word)
        assert len(seen) == n*(n-1)**(k-1)


def test_full_bound_is_maximum_of_two_retained_terms():
    item = scene(38000000)
    arm = placed(item["robot"], item["scene"])
    rng = np.random.default_rng(18250)
    for d in range(1, 5):
        ids = np.array([sorted(rng.choice(7, d, replace=False)) for _ in range(80)])
        limits = arm.limits[ids]
        box = np.sort(rng.uniform(limits[:, :, :1], limits[:, :, 1:], limits.shape), axis=-1)
        both, span = AblatedGeometry(arm, "full").bounds(ids, box)
        proj, a = AblatedGeometry(arm, "no_chord").bounds(ids, box)
        chord, b = AblatedGeometry(arm, "no_projection").bounds(ids, box)
        np.testing.assert_allclose(np.maximum(0., both), np.maximum(proj, chord), atol=1e-12)
        np.testing.assert_equal(span, a)
        np.testing.assert_equal(span, b)


def test_cannot_exclude_uncharged_word_or_group_roots():
    item = scene(38000000)
    arm = placed(item["robot"], item["scene"])
    for name in VARIANTS:
        r = run_search(arm, name, limit=1, caps=(1, 1))
        assert r["lower"] == 1 and r["upper"] is None
        assert all(s["status"] == "UNKNOWN" for s in r["stages"])
        assert arm.meter is None


def test_native_repeat_example_and_no_box_ablation():
    item = scene(38200005)
    arm = placed(item["robot"], item["scene"])
    full = run_search(arm, "full")
    assert full["lower"] == full["upper"] == 3
    assert [j for j, _ in full["path"]] == [1, 3, 1]
    no = run_search(arm, "no_repeat")
    assert (no["lower"], no["upper"]) == (3, 4)
    assert no["stages"][2]["parts"]["2+1"]["skipped"] == 4
    assert no["stages"][2]["parts"]["1+1+1"]["open"] == 0
    bb = run_search(arm, "generic_bb")
    verify_bb(bb, 6)
    direct = bb["stages"][2]["parts"]["1+1+1"]
    assert direct["roots"] == 120 and direct["open"] == 0
    assert bb["lower"] == bb["upper"] == 3
    relaxed = run_search(arm, "no_box_collision")
    assert relaxed["lower"] == 2
    assert not any(p.get("collision") for s in relaxed["stages"] for p in s["parts"].values())


def test_snapshot_uses_only_completed_layers_and_bb_audit_rejects_lost_root():
    rec = deepcopy(records(OUT/"trials.jsonl")[0]["runs"][0]["generic_bb"])
    assert snapshot(rec, 0) == (1, None)
    assert snapshot(rec, rec["stages"][0]["ms"]) == (2, None)
    rec["stages"][0]["parts"]["1"]["roots"] -= 1
    with pytest.raises(ValueError):
        verify_bb(rec, 7)


def test_supplement_reproducible():
    assert summary() == json.loads((OUT/"summary.json").read_bytes())


def test_separate_budget_sensitivity():
    rows = load()
    cases = [r for r in rows if len(r["runs"][0]["full"]["stages"]) == 4]
    extra = records(OUT/"sensitivity.jsonl")
    assert len(extra) == len(cases) == 17
    for old, new in zip(cases, extra, strict=True):
        assert new["seed"] == old["seed"] and new["limit"] == MAX_BOXES*4
        for name in ("full", "generic_bb"):
            r = new["results"][name]
            assert r["lower"] >= 4
            assert sum(v["visited"] for v in r["stages"][3]["parts"].values()) <= new["limit"]
            if r["upper"]:
                assert r["upper"] == 4 and r["audit"]["status"] == "pass"
                assert 0 <= r["audit"]["error_mm"] <= 1
            if name == "full":
                assert r["path"] == old["runs"][0][name]["path"]
