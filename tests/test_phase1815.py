import csv
from pathlib import Path

from arm7.report1815 import audit, read, support


def test_parked_joint_counts_as_used_but_not_changed():
    assert support([0, 1], {"path": [[2, 5], [1, 4], [2, 1]]}) == (1, 2)


def test_development_witnesses():
    counts, witnesses = audit(read())
    assert counts == dict(scenes=384, tight=347, open=33, no_upper=4,
                          gap_tight=40, gap_open=1, gap_on_selected_shortest=39)
    assert len({w["seed"] for w in witnesses}) == len(witnesses) == 41
    assert all(w["changed"] <= w["used"] < w["lower"] <= w["upper"] <= w["witness_commands"]
               for w in witnesses)
    cases = {w["seed"]: w for w in witnesses}
    assert cases[22000053]["joints"] == "2-4-2"
    assert cases[22100019]["lower"] == 4 < cases[22100019]["upper"] == 5
    with Path("examples/phase1815/support_gap.csv").open(encoding="utf8") as f:
        assert list(csv.DictReader(f)) == [{k: str(v) for k, v in w.items()} for w in witnesses]
