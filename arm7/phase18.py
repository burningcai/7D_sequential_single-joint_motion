"""Matched timing and angle ablations on Phase 17.5 native geometry."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .baselines import OFFSETS
from .native17 import STEP, native_model
from .native_arc175 import NativeArc
from .phase175 import evaluate
from .propagate15 import Layer, Propagation
from .robots17 import ROBOTS
from .sets175 import COUNTS, DATA, placed

SOURCE = DATA/"dev.jsonl"
FACTORS = ("grid_first", "grid_any", "continuous_first", "continuous_any")
CORE = ("continuous_any", "warm", "rrt")
METHODS = (*FACTORS, "dense_any", "warm", "rrt")


def candidates(a, b, limits, dense=False):
    """Discrete alternatives share the midpoint and span both directions."""
    lo, hi = limits
    offsets = range(-360, 361, 5) if dense else OFFSETS
    angles = {(a+b)*.5, *(a+d for d in offsets)}
    return sorted(float(x) for x in angles if lo <= x <= hi and min(abs(x-a), abs(x-b)) > 1e-8)


class Controlled(Propagation):
    """Cold propagation. All conditions vary only the allowed entry set."""

    def __init__(self, checker, target, *, method):
        if method not in (*FACTORS, "dense_any"):
            raise ValueError("Unknown cold ablation")
        super().__init__(checker, target, warm=False)
        self.first_only = method.endswith("_first")
        self.angles = method.split("_")[0]

    def make_layer(self, j):
        domain = None
        if self.angles != "continuous":
            values = candidates(self.start[j], self.goal[j], self.arm.limits[j], self.angles == "dense")
            domain = [(x, x) for x in values]
        return Layer(self, j, first_only=self.first_only, entry_domain=domain)


def run_one(item, method, arc, independent, ms):
    factory = None if method in ("warm", "rrt") else partial(Controlled, method=method)
    result = evaluate(item, method, arc, independent, ms, factory=factory)
    if result["status"] != "verified":
        return result
    if result["first_ms"] is None or result["first_ms"] > ms:
        raise AssertionError("Late solution")
    move = result["move"]
    if move:
        i, k = move["insert"], move["restore"]
        joint, angle = result["path"][i-1]
        if (joint != move["joint"] or angle != move["angle"] or k <= i+1
                or result["path"][k-1][0] != joint or (method.endswith("_first") and i != 1)):
            raise AssertionError("Invalid split timing")
        if method.startswith(("grid_", "dense_")):
            j = joint-1
            legal = candidates(arc.arm.degrees[j], result["target"][j], arc.arm.limits[j],
                               method == "dense_any")
            if angle not in legal:
                raise AssertionError("Split outside prescribed grid")
    elif method != "rrt" and item["group"] == "blocked":
        raise AssertionError("Direct solution on screened input")
    return result


def trial(item, ms, repeat, methods):
    fixed = item.get("fixed_target")
    if (fixed is not None) != (item["group"] == "blocked"):
        raise ValueError("Unexpected task or endpoint")
    arc = NativeArc(placed(item["robot"], item["scene"], fixed))
    independent = native_model(item["robot"], item["scene"])
    order = list(methods)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    results = {k: run_one(item, k, arc, independent, ms) for k in order}
    targets = [r["target"] for r in results.values() if r["target"] is not None]
    if any(t != targets[0] for t in targets):
        raise AssertionError("Mismatched endpoints")
    return dict(seed=item["seed"], group=item["group"], robot=item["robot"], results=results)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--repeat", type=int, default=1, help="Method order only")
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    args = p.parse_args()
    if (not np.isfinite(args.ms) or args.ms <= 0 or min(args.repeat, args.workers) < 1
            or len(set(args.methods)) != len(args.methods)):
        p.error("Use positive budgets, repeat index and unique methods")
    items = records(SOURCE)
    run = partial(trial, ms=args.ms, repeat=args.repeat, methods=args.methods)
    if args.seed is not None:
        item = next((r for r in items if r["seed"] == args.seed), None)
        if item is None:
            p.error("Unknown development seed")
        print(json.dumps(run(item), allow_nan=False, indent=2))
        return
    if (len(items) != len(ROBOTS)*sum(COUNTS.values())
            or len({r["seed"] for r in items}) != len(items)
            or any(sum(r["robot"] == n and r["group"] == g for r in items) != c
                   for n in ROBOTS for g, c in COUNTS.items())):
        p.error("Unexpected scene set")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(run, items))
    log = args.output/"episodes.jsonl"
    freeze(log, rows)
    write_json(args.output/"config.json", dict(ms=args.ms, repeat=args.repeat, workers=args.workers,
               methods=args.methods, sha256=fingerprint(SOURCE), log_sha256=fingerprint(log),
               step_deg=STEP, resolution_deg=1e-5, epsilon_deg=.5,
               mujoco=mj.__version__, numpy=np.__version__))
    for g in COUNTS:
        print(args.ms, args.repeat, g, {k: sum(r["results"][k]["status"] == "verified"
              for r in rows if r["group"] == g) for k in args.methods}, flush=True)


if __name__ == "__main__":
    main()
