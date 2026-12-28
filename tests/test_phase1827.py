"""Check malformed certificates through the mathematical verifier, bypassing hashes."""
from copy import deepcopy
import gzip
import json
from pathlib import Path

import numpy as np
import pytest

from arm7.verify1827 import (ROOT, SEEDS, Solids, audit, catalogue, compare, native_model,
                             read_cases, replay_tree, upper, verify)


def packet(seed, mode="strict"):
    return json.loads(gzip.decompress((ROOT/mode/f"{seed}.json.gz").read_bytes()))


def test_entire_archive_and_same_witnesses():
    result = audit(ROOT)
    saved = json.loads((ROOT/"summary.json").read_bytes())
    compare(result, saved)
    history = {r["seed"]: r["prior"]["path"] for r in
               map(json.loads, Path("examples/phase1826/cases.jsonl").read_bytes().splitlines())
               if r["lower"] == 5}
    assert sorted(history) == list(SEEDS)
    for row in result["rows"]:
        seed = row["seed"]
        assert packet(seed, row["mode"])["path"] == history[seed]
        assert row["lower_bound"] == row["upper_bound"] == 5
        assert min(row["min_position_m"], row["min_contact_m"],
                   row["upper"]["min_separation_bound_m"]) > row["guard_m"]
    saved["rows"][0]["cuts"] -= 1
    with pytest.raises(ValueError, match="Archive mismatch"):
        compare(result, saved)


@pytest.mark.parametrize("n", [6, 7])
def test_catalogue_counts(n):
    table = catalogue(n)
    assert sum(len(words) for groups in table.values() for words in groups.values()) == sum(
        n*(n-1)**k for k in range(4))
    assert table[(0, 1)][(0, 1)] == [(0, 1, 0, 1), (1, 0, 1, 0)]
    assert len(table[(0, 1, 2)][(1,)]) == 6
    assert len(table[(0, 1, 2, 3)][()]) == 24


@pytest.fixture(scope="module")
def case():
    item = read_cases()[37200055]
    scene = item["scene"]
    world = Solids(native_model(item["robot"], scene, controller=True), 1e-5)
    limits = list(map(tuple, np.rad2deg(world.m.jnt_range).tolist()))
    return item, world, limits, packet(item["seed"])


def test_missing_support_and_wrong_seed(case):
    item, _, _, data = case
    for bad in (dict(data, trees=data["trees"][:-1]), dict(data, seed=37000015)):
        with pytest.raises(ValueError):
            verify(item, bad)


def test_upper_angle_perturbation_and_noop(case):
    item, world, limits, data = case
    for altered in (data["path"][:-1], data["path"][:-1]+[[5, data["path"][-1][1]+2]],
                    [[3, item["scene"]["angles"][2]]]+data["path"][1:]):
        with pytest.raises(ValueError):
            upper(world, item["scene"], altered, limits)


def find(tree, tag):
    nodes = [tree]
    while nodes:
        v = nodes.pop()
        if v[0] == tag and (tag != "C" or len(v[1]) > 1):
            return v
        if v[0] != "C":
            nodes.extend(v[1:])
    raise AssertionError("Missing fixture")


@pytest.mark.parametrize("attack,reason", [
    ("partition", "Broken partition"), ("group", "multiplicity"), ("order", "Uncovered"),
    ("pair", "Disabled pair"), ("witness", "obstruction"), ("position", "position exclusion"),
    ("nan", "Malformed cut"), ("key", "No such prefix"),
])
def test_tamper_continuous_repeat_tree(case, attack, reason):
    item, world, limits, data = case
    table = catalogue(6)
    ids = (1, 2, 4)
    tree = deepcopy(data["trees"][sorted(table, key=lambda k: (len(k), k)).index(ids)])
    node = find(tree, "C")
    cut = node[1][-1]
    if attack == "partition":
        tree.pop()
    elif attack == "group":
        find(tree, "G").pop()
    elif attack == "order":
        node[1].pop()
    elif attack == "pair":
        cut[2] = cut[3]
    elif attack == "witness":
        cut[4] = [99., 99., 99.]
    elif attack == "position":
        tree = ["P"]
    elif attack == "nan":
        cut[1] = float("nan")
    elif attack == "key":
        cut[0] = [9]
    with pytest.raises(ValueError, match=reason):
        replay_tree(world, item["scene"], ids, table[ids], tree, limits)


def test_loose_evidence_cannot_be_relabelled_strict(case):
    item, _, _, _ = case
    with pytest.raises(ValueError, match="position exclusion|obstruction"):
        verify(item, packet(item["seed"], "baseline"), "strict")
