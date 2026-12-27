"""Matched native-geometry evaluation of anytime RRT, grid and warm propagation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .optimize185 import OptimizedConnect, cost
from .phase14 import propose
from .phase175 import validate
from .phase18 import NativeArc, SOURCE, native_model, placed, run_one
from .report18 import won

BUDGET = 200
METHODS = ("rrt_opt", "grid_any", "warm")
REPEATS = (1, 2, 3)
WORKERS = 4


def optimize(item, arc, independent, ms):
    solver = None

    def build(*args):
        nonlocal solver
        solver = OptimizedConnect(*args)
        return solver

    unknown, queries = arc.unknown, arc.queries
    row, path = propose(item["seed"], "rrt_opt", arc, ms, fixed_target=item.get("fixed_target"),
                        rrt_factory=build)
    row["unknown"] = arc.unknown-unknown
    first = dict(row, method="rrt_first")
    if solver is not None:
        row.update(trees=solver.trees, connections=solver.connections, improvements=solver.improvements,
                   shortcuts=solver.shortcuts, tweaks=solver.tweaks)
    if path is not None:
        first.update(ms=solver.first_ms, checks=solver.first_checks, nodes=solver.first_nodes,
                     distance_queries=solver.first_queries-queries, stop="returned")
        first.pop("arc_nodes")
        first.pop("unknown")
        validate(item, "rrt_first", arc, independent, first, solver.first)
        if cost(arc.arm.degrees, path) > cost(arc.arm.degrees, solver.first):
            raise AssertionError("Lost a better tree connection")
    validate(item, "rrt_opt", arc, independent, row, path)
    return first, row


def trial(item, repeat=1, ms=BUDGET):
    fixed = item.get("fixed_target")
    if (fixed is not None) != (item["group"] == "blocked"):
        raise ValueError("Inconsistent endpoint protocol")
    arc = NativeArc(placed(item["robot"], item["scene"], fixed))
    independent = native_model(item["robot"], item["scene"])
    order = list(METHODS)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    results = {}
    for method in order:
        if method == "rrt_opt":
            results["rrt_first"], results[method] = optimize(item, arc, independent, ms)
        else:
            results[method] = run_one(item, method, arc, independent, ms)
    goals = [r["target"] for r in results.values() if r["target"] is not None]
    if any(q != goals[0] for q in goals):
        raise ValueError("Unmatched endpoints")
    if any(won(r) and r["first_ms"] > ms for r in results.values()):
        raise AssertionError("Late first solution")
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=results)


def run(source, output, repeat):
    items = records(source)
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        rows = list(pool.map(partial(trial, repeat=repeat), items))
    log = output/"episodes.jsonl"
    freeze(log, rows)
    write_json(output/"config.json", dict(input_sha256=fingerprint(source), repeat=repeat,
               ms=BUDGET, workers=WORKERS, methods=METHODS, log_sha256=fingerprint(log)))
    for group in ("position", "blocked"):
        print(repeat, group, {m: sum(won(r["results"][m]) for r in rows if r["group"] == group)
                              for m in METHODS}, flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--dev", type=Path, help="One development run in a new directory")
    mode.add_argument("--seed", type=int, help="Inspect a single Phase 17.5 development case")
    mode.add_argument("--test", type=Path, help="Directory containing a frozen Phase 18.5 suite")
    p.add_argument("--output", type=Path, help="New directory for all three test repetitions")
    args = p.parse_args()
    if args.seed is not None:
        item = next((r for r in records(SOURCE) if r["seed"] == args.seed), None)
        if item is None:
            p.error("Unknown development seed")
        print(json.dumps(trial(item), indent=2, allow_nan=False))
    elif args.dev:
        run(SOURCE, args.dev, 1)
    else:
        from .sets185 import verify
        if args.output is None:
            p.error("--test requires --output")
        source = verify(args.test)
        args.output.mkdir(parents=True, exist_ok=False)
        for i in REPEATS:
            run(source, args.output/f"r{i}", i)
