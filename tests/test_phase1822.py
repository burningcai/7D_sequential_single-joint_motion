import copy
import json
from xml.etree import ElementTree

import numpy as np
import pytest

from arm7 import phase1821 as p
from arm7.audit12 import fingerprint
from arm7.audit1822 import DATA, calls, check_cover, read, table, trace
from arm7.phase1822 import check_history, read_job, schedule
from arm7.plot1822 import comparisons, figure
from arm7.report1822 import analyze, validate


@pytest.fixture(scope="module")
def archive():
    return read(DATA)


def test_complete_primary_and_summary(archive):
    items, trials, audits = archive
    assert len(items) == 576 and len(audits) == 384
    assert sum(len(r["results"]) for t in trials for r in t) == 6912
    report = analyze(trials, audits)
    assert report == json.loads((DATA/"summary.json").read_text(encoding="utf8"))
    for name, draw in (("primary", figure), ("online", comparisons)):
        svg = draw(report)
        assert svg == (DATA/(name+".svg")).read_text(encoding="utf8")
        ElementTree.fromstring(svg)
    # Independent reconstruction of the numerators and matched command contrast.
    all_results = report["all"]
    bound = all_results["offline"]
    assert bound["tight"] == sum(a["bounds"]["upper"] == a["bounds"]["lower"] for a in audits)
    assert bound["geometric_tight"] == sum(
        a["bounds"]["upper"] == a["bounds"]["geometric"] for a in audits)
    assert bound["tight"] == sum(bound["exact"].values())
    assert bound["tight"]+len(bound["open_gap"])+len(bound["no_upper"]) == 384
    assert bound["tight_gain_pp"]["delta"] == pytest.approx(
        100*(bound["tight"]-bound["geometric_tight"])/384)
    paired = bound["sparse_vs_guard64"]
    changes = []
    for block in zip(*trials, strict=True):
        if block[0]["group"] != "position":
            continue
        values = [r["results"] for r in block]
        if all("path" in v[m] for v in values for m in ("guard64", "sparse")):
            changes.append(np.mean([len(v["sparse"]["path"])-len(v["guard64"]["path"])
                                    for v in values]))
    assert len(changes) == paired["common_all"]
    assert np.mean(changes) == pytest.approx(paired["commands"]["delta"])
    for g in p.COUNTS:
        for effect in all_results[g]["comparisons"].values():
            assert sum(effect["commands_by_run"].values()) == sum(x["both"] for x in effect["counts"])


def test_cover_and_trace(archive):
    items, trials, audits = archive
    assert table(list(calls(trials))) == (DATA/"calls.csv").read_text(encoding="utf8")
    rows = list(trace(items, trials, audits))
    assert table(rows) == (DATA/"evidence.csv").read_text(encoding="utf8")
    by_seed = {r["seed"]: r for r in items}
    bad = copy.deepcopy(audits[0])
    bad["audit"]["positions"] += 1
    with pytest.raises(ValueError, match="geometric cross-check"):
        check_cover(by_seed[bad["seed"]], bad)
    bad = copy.deepcopy(next(a for a in audits if a["search"]["lower"] == 4))
    bad["search"]["stages"]["3"]["unresolved"] += 1
    with pytest.raises(ValueError, match="Open branch"):
        check_cover(by_seed[bad["seed"]], bad)


def test_reject_changed_records(archive):
    items, trials, audits = archive
    first = trials[0]
    i = next(i for i, r in enumerate(first) if r["group"] == "blocked"
             and p.won(r["results"]["order"]))
    row = copy.deepcopy(first[i])
    mutated = [first[:i]+[row]+first[i+1:], *trials[1:]]
    v = row["results"]["order"]
    v["best_ms"] = 201
    with pytest.raises(ValueError, match="Late accepted"):
        validate(items, mutated, audits)
    v["best_ms"] = first[i]["results"]["order"]["best_ms"]
    v["path"][0][1] += 10
    with pytest.raises(ValueError, match="Invalid path"):
        validate(items, mutated, audits)
    row["results"] = dict(reversed(row["results"].items()))
    with pytest.raises(ValueError, match="reordered"):
        validate(items, mutated, audits)
    assert len(list(schedule(items, 1))) == 576
    with pytest.raises(ValueError, match="overlap"):
        check_history([p.phase1811.dev()[0]])


def test_corrupt_or_ambiguous_checkpoints(tmp_path):
    base = tmp_path/"7"
    assert read_job(base) is None
    src = tmp_path/"item"
    src.write_bytes(b'{"seed":7}')
    dest = tmp_path/f"7.{fingerprint(src)}.json"
    src.rename(dest)
    assert read_job(base) == {"seed": 7}
    dest.write_bytes(b'{"seed":8}')
    with pytest.raises(ValueError, match="Corrupt"):
        read_job(base)
    (tmp_path/"7.copy.json").write_bytes(dest.read_bytes())
    with pytest.raises(ValueError, match="Corrupt"):
        read_job(base)
