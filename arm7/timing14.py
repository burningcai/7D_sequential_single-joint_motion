"""Isolate insertion timing under the same 42 fixed offsets without a time cap."""
import argparse
from collections import Counter
from pathlib import Path

import numpy as np

from .audit12 import DATA, Verifier, fingerprint, records, write_json
from .baselines import Budget, OFFSETS
from .env import ReachEnv
from .ik import IKSolver
from .intervals import ArcChecker
from .yield14 import YieldSearch


def classify(row, env, arc, verifier):
    layout = row["scene"]
    env.reset(options=layout)
    env.arm.meter = Budget()
    try:
        target = next((q for _, q in IKSolver(env.arm).candidates(
            np.random.default_rng(row["seed"]))), None)
        if target is None:
            return dict(status="no_endpoint")
        search = YieldSearch(arc, target, fixed=True)
        f = search.subsets()
        if search.active in f:
            return dict(status="direct")
        b = search.subsets(reverse=True)
        for first in (True, False):
            search.first_only = first
            search.wide_search(f, b)
            if not search.best:
                continue
            audit = verifier.replay(layout, search.best, clearance=False)
            if not audit["success"]:
                raise RuntimeError(f"Independent replay failed for {row['seed']}")
            return dict(status="first" if first else "middle_only",
                        path=search.best, move=search.move, error_mm=audit["error_mm"])
        return dict(status="unresolved")
    finally:
        env.arm.meter = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    options = p.parse_args()
    source = DATA/"hard.jsonl"
    env = ReachEnv(hybrid=True, multi=True)
    arc, verifier = ArcChecker(env.scene), Verifier()
    results = {r["seed"]: classify(r, env, arc, verifier) for r in records(source)}
    stats = Counter(r["status"] for r in results.values())
    print(stats)
    print([s for s, v in results.items() if v["status"] == "middle_only"])
    write_json(options.output, dict(sha256=fingerprint(source), offsets=OFFSETS,
                                   summary=dict(stats), results=results))


if __name__ == "__main__":
    main()
