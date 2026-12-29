from collections import Counter
from copy import deepcopy
import csv
from hashlib import sha256
from itertools import product
import json
from math import comb
from xml.etree import ElementTree
from zipfile import ZipFile

import pytest

from arm7.audit12 import records
from arm7.phase1830 import (METHODS, N, PILOT, REPS, ROBOTS, ROOT, orders, power,
                            settings)
from arm7.report1830 import compute, snapshot, summary, validate
from arm7.search1830 import search
from arm7.plot1830 import render
from arm7.sets175 import placed


def test_schedule_each_robot_round_and_slot():
    for name in ROBOTS:
        for r in range(REPS):
            rows = orders(name, r)
            assert all(set(row) == set(METHODS) for row in rows)
            for slot in zip(*rows, strict=True):
                assert Counter(slot) == {m: N//4 for m in METHODS}
    assert .87 < power(.2, .08) < .90
    assert .48 < power(.2, .05) < .51


def test_cutoffs_do_not_infer_a_bound_through_an_unknown_layer():
    sample = dict(stages=[dict(ms=t, status=s) for t, s in
                          [(10, "EXCLUDED"), (200, "UNKNOWN"), (300, "EXCLUDED"),
                           (1000, "VERIFIED")]])
    assert snapshot(sample, 9) == (1, None)
    assert snapshot(sample, 999) == (2, None)
    assert snapshot(sample, 1000) == (2, 4)


def test_timeout_never_accepts_an_unfinished_layer():
    item = records(PILOT)[0]
    arm = placed(item["robot"], item["scene"])
    for method in METHODS:
        v = search(arm, method, limit=1e-8)
        assert not v["stages"] and not v["path"] and v["stop"] == "timeout"
        assert arm.meter is None


def test_broken_layer_and_overdue_results_cannot_pass():
    item = records(PILOT)[0]
    arm = placed(item["robot"], item["scene"])
    result = search(arm, "generic_bb")
    validate(result, "generic_bb", 7)
    assert result["stages"][0]["status"] == "EXCLUDED"
    bad = deepcopy(result)
    bad["stages"][0]["parts"]["1"]["roots"] += 1
    with pytest.raises(ValueError, match="frontier"):
        validate(bad, "generic_bb", 7)
    bad = deepcopy(result)
    bad["stages"][-1]["ms"] = 5001
    with pytest.raises(ValueError, match="timestamp"):
        validate(bad, "generic_bb", 7)


def test_pool_uses_only_the_same_repeat_and_time():
    solved = dict(stages=[dict(ms=1, status="EXCLUDED"), dict(ms=201, status="VERIFIED")])
    pending = dict(stages=solved["stages"][:1])
    data = [dict(robot=m, seed=i, runs=[{name: solved if name == "full" and r == 0 else pending
                                         for name in METHODS} for r in range(REPS)])
            for m in ROBOTS for i in range(N)]
    first, _ = summary(data, 200)
    after, _ = summary(data, 1000)
    assert first["methods"]["generic_bb"]["fixed"] == 0
    assert after["methods"]["generic_bb"]["fixed"] == 300
    assert after["methods"]["generic_bb"]["own"] == 0
    assert after["full_minus"]["generic_bb"]["own"]["pp"] == pytest.approx(100/3)


def test_all_sealed_logs_and_paired_recomputation():
    assert settings() == json.loads((ROOT/"lock.json").read_bytes())
    report, csv = compute(ROOT)
    assert report == json.loads((ROOT/"summary.json").read_bytes())
    figure = render(report)
    ElementTree.fromstring(figure)
    assert figure == (ROOT/"comparison.svg").read_text(encoding="utf8")
    assert csv == (ROOT/"snapshots.csv").read_text(encoding="utf8")
    assert (report["scenes"], report["runs"], report["previous"]) == (300, 3600, 2416)
    assert len(csv.splitlines()) == 10801
    assert report["primary"] == report["cuts"]["1000"]["full_minus"]["generic_bb"]["own"]
    for name in METHODS:
        prior = 0
        for ms in ("200", "1000", "5000"):
            r = report["cuts"][ms]["methods"][name]
            assert prior <= r["own"] <= min(r["fixed"], r["path"]) <= 900
            assert r["path"]+r["unknown_upper"] == 900
            assert sum(r["by_robot"].values()) == r["own"]
            prior = r["own"]
        assert sum(report["work"][name]["stops"].values()) == 900


def test_independent_root_and_deadline_accounting():
    # Derive expected roots directly from words and count closed prefixes
    # without using snapshot(), layer() or the bootstrap implementation.
    with ZipFile(ROOT/"logs.zip") as z:
        trials = list(map(json.loads, z.read("trials.jsonl").splitlines()))
        inputs = list(map(json.loads, z.read("scenes.jsonl").splitlines()))
    with (ROOT/"snapshots.csv").open(encoding="utf8", newline="") as f:
        log = {(int(r["seed"]), int(r["repeat"]), r["method"], int(r["ms"])): r
               for r in csv.DictReader(f)}
    assert len(log) == 10800
    counts = {}
    for n in (6, 7):
        for k in range(1, 5):
            counts[n, k] = Counter(
                "+".join(map(str, sorted(Counter(w).values(), reverse=True)))
                for w in product(range(n), repeat=k) if all(a != b for a, b in zip(w, w[1:])))
    for item, trial in zip(inputs, trials, strict=True):
        n = len(item["scene"]["angles"])
        for repeat, run in enumerate(trial["runs"], 1):
            for m, v in run.items():
                for k, stage in enumerate(v["stages"], 1):
                    if stage["status"] == "VERIFIED":
                        continue
                    parts = {shape: p["roots"] for shape, p in stage["parts"].items()}
                    if m == "generic_bb":
                        assert parts == counts[n, k]
                    else:
                        assert parts["+".join(["1"]*k)] == comb(n, k)
                        if k == 4:
                            assert 2*parts["2+2"] == v["stages"][2]["parts"]["2+1"]["roots"]
                            assert parts["2+1+1"] % 3 == 0
            for ms in (200, 1000, 5000):
                available = [len(v["path"]) for v in run.values()
                             if v["path"] and v["stages"][-1]["ms"] <= ms]
                pool = min(available, default=None)
                for m, v in run.items():
                    r = log[item["seed"], repeat, m, ms]
                    prefix = 0
                    for stage in v["stages"]:
                        if stage["ms"] > ms or stage["status"] != "EXCLUDED":
                            break
                        prefix += 1
                    length = len(v["path"]) if v["path"] and v["stages"][-1]["ms"] <= ms else None
                    assert int(r["lower"]) == prefix+1
                    assert r["upper"] == str(length or "")
                    assert r["pool"] == str(pool or "")
                    assert int(r["own"]) == (length == prefix+1)
                    assert int(r["fixed"]) == (pool == prefix+1)


def test_saved_results_match_pre_resume_checkpoint_hashes():
    """Recover the original checkpoint bytes from the portable trial log."""
    before = json.loads((ROOT/"before_resume.json").read_bytes())
    with ZipFile(ROOT/"logs.zip") as z:
        source = sha256(z.read("source.json").replace(b"\r\n", b"\n")).hexdigest()
        rows = {str(v["seed"])+".json": v for v in map(json.loads, z.read("trials.jsonl").splitlines())}
        starts = z.read("attempts.txt").decode().splitlines()
    assert starts == ["0 completed at launch", f"{len(before)} completed at launch"]
    assert len(before) == 257
    for name, digest in before.items():
        original = dict(lock=source, result=rows[name])
        raw = (json.dumps(original, indent=2, allow_nan=False)+"\n").encode()
        assert sha256(raw).hexdigest() == digest
