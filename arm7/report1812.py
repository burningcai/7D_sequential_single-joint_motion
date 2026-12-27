"""Summarize verified command bounds and replay either side of the comparison."""
import argparse
from collections import Counter
from itertools import chain
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, records, write_json
from .audit1812 import load
from .phase1812 import DATA, tasks
from .replay189 import play

FILES = ("settings.json", "episodes.jsonl", "config.json", "audit.jsonl", "travel.jsonl")


def describe(rows):
    four = [r for r in rows if r["previous"] == 4]
    ms = [r["ms"] for r in rows]
    return dict(n=len(rows), before=sum(r["previous_lower"] == r["previous"] for r in rows),
                tight=sum(r["tight"] for r in rows),
                improved=sum(r["previous"] != r["upper"] for r in rows),
                exact=dict(Counter(str(r["upper"]) for r in rows if r["tight"])),
                gaps=dict(Counter(str(r["upper"]) for r in rows if not r["tight"])),
                four=len(four), shorter=sum(r["upper"] < 4 for r in four),
                four_tight=sum(r["lower"] == 4 for r in four),
                median_ms=float(np.median(ms)), p95_ms=float(np.percentile(ms, 95)), max_ms=max(ms))


def analyze(folder):
    rows = load(folder)
    audit = records(folder/"audit.jsonl")
    costs = records(folder/"travel.jsonl")
    changed = []
    for row, counters, task in zip(rows, audit, tasks(), strict=True):
        group, item, rep, old, lower = task
        previous = len(old["path"]) if old else None
        result = row["search"]
        expected = min([len(v["path"]) for v in (old, row["witness"]) if v] or [None])
        if (row["seed"] != item["seed"] or row["seed"] != counters["seed"]
                or row["group"] != group or row["robot"] != item["robot"] or rep != row["repeat"]
                or previous != row["previous"] or lower != row["previous_lower"]
                or row["lower"] != max(lower, result["lower"]) or row["upper"] != expected
                or row["tight"] != (row["lower"] == expected)
                or (expected is not None and expected < row["lower"])):
            raise ValueError("Inconsistent bounds or task identifiers")
        stages = list(result["stages"].values())
        parts = list(chain(stages, result["stages"].get("3", {}).get("repeated", [])))
        for key, name in (("contact", "contacts"), ("blocked", "blocked")):
            if sum(p.get(key, 0) for p in parts) != counters[name]:
                raise ValueError("Missing collision cross-check")
        if result["lower"] == 4:
            if (len(stages) != 3 or any(s.get("unresolved", 1) for s in parts)
                    or any(s["roots"]+s["splits"] != s["contact"]+s["blocked"]+s["geometry"]
                           for s in parts)):
                raise ValueError("Incomplete exclusion")
        if previous == 4 and expected == row["lower"] == 3:
            changed.append((row, old))
    for record, (row, old) in zip(costs, changed, strict=True):
        if (record["seed"] != row["seed"] or record["previous_deg"] != old["audit"]["rotation_deg"]
                or record["initial_deg"] != row["witness"]["audit"]["rotation_deg"]
                or not 0 <= record["lower_deg"] <= record["upper_deg"]+1e-7
                or record["upper_deg"] > record["initial_deg"]+1e-7
                or record["upper_deg"] != record["best"]["audit"]["rotation_deg"]
                or record["best"]["audit"]["status"] != "pass" or len(record["best"]["path"]) != 3
                or record["necessarily_longer"] != (record["lower_deg"] > record["previous_deg"]+1e-6)):
            raise ValueError("Inconsistent travel comparison")
    old, initial, lb, best = np.array([[r[k] for k in ("previous_deg", "initial_deg", "lower_deg",
                                                     "upper_deg")] for r in costs]).T
    groups = {g: describe([r for r in rows if r["group"] == g]) for g in ("dev", "fresh")}
    return dict(files={f: fingerprint(folder/f) for f in FILES}, all=describe(rows), groups=groups,
                audit={k: sum(r[k] for r in audit) for k in audit[0] if k != "seed"},
                travel=dict(n=len(costs), mean_previous=float(old.mean()), mean_initial=float(initial.mean()),
                            mean_best=float(best.mean()), median_gap=float(np.median(best-lb)),
                            max_gap=float(max(best-lb)), improved=int((best < initial-1e-7).sum()),
                            lower_exceeds_previous=int((lb > old+1e-6).sum()),
                            better_both=int((best < old-1e-6).sum())))


def select(seed, at="best", folder=DATA):
    rows = load(folder)
    costs = {r["seed"]: r for r in records(folder/"travel.jsonl")}
    for r, task in zip(rows, tasks(), strict=True):
        if r["seed"] != task[1]["seed"]:
            raise ValueError("Mismatched archive")
        if r["seed"] != seed:
            continue
        item, old = task[1], task[3]
        shorter = costs[seed]["best"] if seed in costs else r["witness"]
        paths = [v for v in (old, shorter) if v]
        if at == "best" and paths:
            path = min(paths, key=lambda v: (len(v["path"]), v["audit"]["rotation_deg"]))
        elif at == "previous":
            path = old
        elif at == "witness":
            path = r["witness"]
        else:
            path = None
        if not path:
            raise ValueError("No verified path for this selection")
        return item, path["target"], dict(at=at, lower=r["lower"], upper=r["upper"],
                                         path=path["path"], audit=path["audit"])
    raise ValueError("Unknown development seed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    p.add_argument("--at", choices=("previous", "best", "witness"), default="best")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if args.output:
        if args.output.exists():
            p.error("Choose a new file")
        write_json(args.output, analyze(args.input))
    else:
        try:
            case = select(args.seed, args.at, args.input)
        except ValueError as exc:
            p.error(str(exc))
        play(*case, view=args.view)
