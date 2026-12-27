"""Post-hoc timing counterexamples. Independent search, shared native geometry."""
import argparse
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, records, write_json
from .exclude15 import verify
from .phase18 import NativeArc, SOURCE, candidates, native_model, placed, run_one
from .yield14 import YieldSearch


def audit(item):
    goal = np.asarray(item["fixed_target"])
    arc = NativeArc(placed(item["robot"], item["scene"], goal))
    independent = native_model(item["robot"], item["scene"])
    first = verify(arc, goal, first_only=True)
    if not first["excluded"] or not np.allclose(first["excluded_deg"], np.ptp(arc.arm.limits, axis=1)):
        raise AssertionError("Incomplete first-only exclusion")
    # Enumerate every legal joint/angle with the Phase 14 forward/backward
    # subset algorithm rather than using Phase 15's lazy propagation cuts.
    search = YieldSearch(arc, goal)
    forward, backward = search.subsets(), search.subsets(reverse=True)
    if search.active in forward:
        raise AssertionError("Direct order exists")
    tested = 0
    before = arc.unknown
    for j in search.bits:
        for x in candidates(search.start[j], goal[j], arc.arm.limits[j]):
            tested += 1
            if search.layer(forward, backward, j, x) is not None:
                raise AssertionError("Grid path exists")
    if arc.unknown != before or before:
        raise AssertionError("Unresolved edge in enumeration")
    feasible = {}
    for k in ("dense_any", "continuous_any"):
        r = run_one(item, k, arc, independent, 5000.)
        if r["status"] != "verified" or r["move"]["insert"] <= 1:
            raise AssertionError("Expected a verified interior split")
        feasible[k] = {key: r[key] for key in ("move", "path", "audit", "stop")}
    return dict(seed=item["seed"], robot=item["robot"], first_only=first,
                grid_cases_exhausted=tested, paths=feasible)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    items = {r["seed"]: r for r in records(SOURCE)}
    results = [audit(items[s]) for s in (22250037, 22250041)]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    write_json(args.output, dict(source=fingerprint(SOURCE), cases=results))
