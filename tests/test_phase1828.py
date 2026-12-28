import json
from math import factorial
from pathlib import Path

import pytest

from arm7.phase1828 import geometric_leaves, run, support_proof

ROOT = Path("examples/phase1828")


def test_support_minima_reverified_against_strict_trees():
    saved = json.loads((ROOT/"support.json").read_bytes())
    fresh = run()
    assert fresh["scene_archive_sha256"] == saved["scene_archive_sha256"]
    assert [row["gap"] for row in fresh["rows"]] == [1, 1, 2]
    for result, expected in zip(fresh["rows"], saved["rows"], strict=True):
        samples = result.pop("direct_order_contacts")
        old = expected.pop("direct_order_contacts")
        assert result == expected
        assert len({tuple(x["order"]) for x in samples}) == factorial(result["endpoint_min"])
        for x, y in zip(samples, old, strict=True):
            assert x.pop("overlap_bound_m") == pytest.approx(y.pop("overlap_bound_m"), abs=1e-10)
            assert x == y


def test_contact_leaf_is_not_position_evidence():
    assert geometric_leaves([0, ["P"], ["P"]]) == 2
    with pytest.raises(ValueError):
        geometric_leaves([0, ["P"], ["G", ["C", []]]])
    with pytest.raises(ValueError):
        support_proof(3, [["P"]]*6, 2)


def test_search_provenance():
    log = json.loads((ROOT/"search.json").read_bytes())
    keys = [key for query in log["undermind"] for key in query["keys"]]
    assert (len(keys), len(set(keys))) == (136, 124)
    assert sum(map(len, log["web"].values())) == 47
    assert len(log["arxiv_full_text_queries"]) == 4
