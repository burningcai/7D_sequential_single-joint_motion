from collections import Counter
from copy import deepcopy
from itertools import product
import json
import random

import pytest

from arm7.audit12 import records
from arm7.cover1825 import search
from arm7.orders1825 import METHODS, X, U, V, solve, step, words
from arm7.phase1825 import ROOT, order, signature
from arm7.report1825 import check_row, summary
from arm7.sets175 import placed


@pytest.mark.parametrize("counts", [(1,), (1, 1), (1, 0, 2), (2, 2), (1, 2, 1), (1, 1, 1, 1)])
def test_matched_solvers(counts):
    rng = random.Random(1825)
    edges = [(r, j) for r in product(*(range(m+1) for m in counts))
             for j, m in enumerate(counts) if r[j] < m]
    for _ in range(60):
        labels = {key: rng.choice([X, U, V]) for key in edges}
        for goal in (X, U, V):
            expected = solve("words", counts, lambda r, j: labels[r, j], goal)[0]
            for method in METHODS[1:]:
                calls = Counter()

                def edge(r, j):
                    calls[r, j] += 1
                    return labels[r, j]

                result, path = solve(method, counts, edge, goal)
                assert result == expected and all(v == 1 for v in calls.values())
                if result == V:
                    assert path in words(counts)
                    r = (0,)*len(counts)
                    for j in path:
                        assert labels[r, j] == V
                        r = step(r, j)
                else:
                    assert path == ()


def test_must_not_reject_possible_path_after_failed_witness_search():
    for method in METHODS:
        assert solve(method, (2, 2), lambda r, j: U, V) == (U, ())
        assert solve(method, (2, 2), lambda r, j: X, U) == (X, ())
        assert solve(method, (2, 2), lambda r, j: V, U) == (U, ())
        with pytest.raises(ValueError):
            solve("typo", (2, 2), lambda r, j: V, V)


def test_all_native_solvers_match_at_four_commands():
    scenes = records(ROOT/"scenes.jsonl")
    rows = records(ROOT/"trials.jsonl")
    index = min((i for i, row in enumerate(rows) if row["runs"][0]["memo"]["upper"] == 4),
                key=lambda i: rows[i]["runs"][0]["words"]["stages"][-1]["sweeps"])
    scene, row = scenes[index], rows[index]
    arm = placed(scene["robot"], scene["scene"])
    for method in METHODS:
        result = search(arm, method)
        assert arm.meter is None
        data = row["runs"][0][method]
        assert signature(result) == signature(data)
        assert [list(cmd) for cmd in result["path"]] == data["path"]
        assert result["stages"][-1]["checks"] == data["stages"][-1]["checks"]


def test_audit_rejects_corrupted_accounting_and_missing_witness():
    scenes = records(ROOT/"scenes.jsonl")
    rows = records(ROOT/"trials.jsonl")
    index = next(i for i, row in enumerate(rows) if row["audits"])
    row = deepcopy(rows[index])
    row["runs"][0]["memo"]["stages"][0]["parts"]["1"]["open"] += 1
    with pytest.raises(ValueError):
        check_row(scenes[index], row)
    row = deepcopy(rows[index])
    row["audits"].clear()
    with pytest.raises(ValueError):
        check_row(scenes[index], row)


def test_complete_archive_and_slot_balance():
    report = summary()
    assert report == json.loads((ROOT/"summary.json").read_bytes())
    scenes = records(ROOT/"scenes.jsonl")
    for robot in report["robots"]:
        for r in range(3):
            schedule = [order(i["seed"], r) for i in scenes if i["robot"] == robot]
            for col in zip(*schedule, strict=True):
                assert Counter(col) == dict.fromkeys(METHODS, 6)
    assert report["overall"]["n"] == 72
    assert sum(report["overall"]["bounds"].values()) == 72


def test_posthoc_cross_checks_are_separate_from_the_benchmark():
    data = json.loads((ROOT/"audit.json").read_bytes())
    rows = records(ROOT/"trials.jsonl")
    for old, row in zip(data["cross_checks"], rows, strict=True):
        baseline = row["runs"][0]["memo"]
        assert old["seed"] == row["seed"]
        assert old["lower"] == baseline["lower"]
        assert old["upper"] == (3 if baseline["upper"] == 3 else None)
    diag, = data["diagnostic"]
    assert diag["seed"] == 38200013 and diag["cap"] == 3072
    assert "path" not in diag and any(part["open"] for part in diag["parts"].values())
    for part in diag["parts"].values():
        assert part["roots"]+part["split"] == part["position"]+part["collision"]+part["open"]
