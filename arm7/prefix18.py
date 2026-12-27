"""Exploratory paired audit of the actual warm incumbent before propagation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .phase175 import evaluate, validate
from .phase18 import NativeArc, Propagation, SOURCE, native_model, placed
from .sets175 import COUNTS


class Recorded(Propagation):
    prefix = None

    def initial_path(self):
        try:
            super().initial_path()
        finally:
            self.prefix = self.meter.elapsed, self.best, self.move


def trial(item):
    arc = NativeArc(placed(item["robot"], item["scene"], item.get("fixed_target")))
    independent = native_model(item["robot"], item["scene"])
    search = None

    def build(*args):
        nonlocal search
        search = Recorded(*args)
        return search

    full = evaluate(item, "recorded", arc, independent, 200., factory=build)
    if search is None or search.prefix is None:
        prefix = full  # No IK, direct order, or timeout before the warm stage.
    else:
        elapsed, path, move = search.prefix
        prefix = validate(item, "prefix", arc, independent,
                          dict(target=full["target"], ms=elapsed, move=move, status="no_incumbent"), path)
    if "audit" in prefix and ("audit" not in full or
            full["audit"]["rotation_deg"] > prefix["audit"]["rotation_deg"]+1e-7):
        raise AssertionError("Incumbent lost")
    return dict(seed=item["seed"], group=item["group"], robot=item["robot"], prefix=prefix, full=full)


def summary(rows):
    common = [r for r in rows if "audit" in r["prefix"]]
    moves = [r for r in common if r["prefix"]["move"]]
    saved = [r["prefix"]["audit"]["rotation_deg"]-r["full"]["audit"]["rotation_deg"]
             for r in moves]
    return dict(count=len(rows), prefix=len(common), full=sum("audit" in r["full"] for r in rows),
                prefix_splits=len(moves), improved=sum(x > 1e-6 for x in saved),
                saved_per_split_deg=float(np.mean(saved)) if saved else None,
                mean_ms={k: float(np.mean([r[k]["ms"] for r in rows])) for k in ("prefix", "full")},
                rescued=[r["seed"] for r in rows if "audit" not in r["prefix"] and "audit" in r["full"]])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(trial, records(SOURCE)))
    freeze(args.output/"prefix.jsonl", rows)
    results = {g: summary([r for r in rows if r["group"] == g]) for g in COUNTS}
    print(results)
    write_json(args.output/"prefix.json", dict(ms=200, workers=4, source=fingerprint(SOURCE),
                                              results=results))
