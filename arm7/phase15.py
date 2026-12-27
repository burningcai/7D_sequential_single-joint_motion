"""Matched Phase 14 / continuous search experiments with fixed-endpoint bounds."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from . import phase14
from .audit12 import fingerprint, freeze, records, write_json
from .propagate15 import Propagation

METHODS = ("prior", "warm", "cold")
RESOLUTION = 1e-5


def init(options):
    global args
    args = options
    phase14.init(options, RESOLUTION)


def evaluate(item, method, *, factory=Propagation):
    if method == "prior":
        return phase14.evaluate(item, "any")
    solver = None

    def create(arc, target):
        nonlocal solver
        solver = factory(arc, target, epsilon=args.epsilon, warm=method == "warm")
        return solver

    row = phase14.evaluate(item, method, search_factory=create)
    if solver is None:
        return row
    d = len(solver.bits)
    win = row["status"] == "verified"
    n_min = d
    if solver.count_min and solver.stop != "direct":
        n_min += 2 if solver.stop == "excluded" else 1
    lower = solver.base + solver.lower if math.isfinite(solver.lower) else None
    gap = None
    if win:
        if lower is None or row["audit"]["rotation_deg"]+1e-7 < lower:
            raise AssertionError("Contradictory travel bounds")
        gap = max(0., row["audit"]["rotation_deg"]-lower)
    row.update(probes=solver.probes, skips=solver.skips, active=d, min_commands_bound=n_min,
               count_optimal=win and n_min == len(row["path"]), lower_deg=lower,
               gap_deg=gap, base_deg=solver.base)
    row["bounded"] = row["count_optimal"] and gap <= args.epsilon+1e-8
    return row


def trial(item):
    order = list(args.methods)
    np.random.default_rng(item["seed"]+args.repeat*100000000).shuffle(order)
    data = {method: evaluate(item, method) for method in order}
    targets = [r["target"] for r in data.values() if r["target"] is not None]
    if any(t != targets[0] for t in targets):
        raise AssertionError("Mismatched endpoints")
    for r in data.values():
        if r["status"] == "rejected":
            raise AssertionError(f"Postcheck failed at {item['seed']}")
        if r["status"] == "verified":
            for v in data.values():
                if (v.get("min_commands_bound", 0) > len(r["path"])
                        or (v.get("lower_deg") or 0.) > r["audit"]["rotation_deg"]+1e-7):
                    raise AssertionError(f"Counterexample to lower bound at {item['seed']}")
    return dict(seed=item["seed"], results=data)


def summarize(rows):
    result = phase14.summarize(rows)["methods"]
    for method, stats in result.items():
        if method == "prior":
            continue
        data = [r["results"][method] for r in rows]
        wins = [r for r in data if r["status"] == "verified"]
        stats.update(count_optimal=sum(r["count_optimal"] for r in wins),
                     bounded=sum(r["bounded"] for r in wins),
                     gaps=phase14.mean(wins, "gap_deg"),
                     max_gap=max((r["gap_deg"] for r in wins), default=None),
                     skips=sum(r.get("skips", 0) for r in data))
    paired = {}
    if "warm" in result:
        for other in result.keys()-{"warm"}:
            both = [r["results"] for r in rows if all(r["results"][m]["status"] == "verified"
                                                       for m in (other, "warm"))]
            paired[other] = dict(count=len(both), **{
                m: phase14.mean([r[m]["audit"] for r in both], "rotation_deg") for m in (other, "warm")})
    return dict(count=len(rows), methods=result, paired_deg=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=11000074)
    p.add_argument("--method", choices=METHODS, default="warm")
    p.add_argument("--output", type=Path)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--groups", nargs="+", choices=tuple(phase14.SOURCES), default=("hard",))
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--epsilon", type=float, default=.5, help="Allowed total travel gap in degrees")
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    options = p.parse_args()
    if (not math.isfinite(options.ms) or options.ms <= 0
            or not math.isfinite(options.epsilon) or options.epsilon < 1e-6
            or min(options.workers, options.repeat) < 1
            or len(set(options.groups)) != len(options.groups)
            or len(set(options.methods)) != len(options.methods)):
        p.error("Check time, tolerance, workers and unique methods / groups")
    if options.output is None:
        init(options)
        row = next((r for source in phase14.SOURCES.values() for r in records(source)
                    if r["seed"] == options.seed), None)
        if row is None:
            p.error("Unknown development seed")
        print(json.dumps(dict(seed=options.seed, **evaluate(row, options.method)), indent=2, allow_nan=False))
        return
    root = options.output
    root.mkdir(parents=True, exist_ok=False)
    report = {}
    with ProcessPoolExecutor(options.workers, initializer=init, initargs=(options,)) as pool:
        for group in options.groups:
            source = phase14.SOURCES[group]
            rows = list(pool.map(trial, records(source)))
            freeze(root/(group+".jsonl"), rows)
            report[group] = dict(sha256=fingerprint(source), **summarize(rows))
            print(group, {k: (v["verified"], v.get("bounded")) for k, v in
                          report[group]["methods"].items()}, flush=True)
    config = dict(vars(options), output=str(root), numpy=np.__version__, mujoco=mj.__version__,
                  verify_deg=.009, resolution_deg=RESOLUTION)
    write_json(root/"metrics.json", dict(config=config, report=report))


if __name__ == "__main__":
    main()
