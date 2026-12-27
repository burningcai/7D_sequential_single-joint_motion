"""Fixed-configuration comparison on the two blocked development cohorts only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .anytime189 import CachedArc, plan
from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .baselines import Budget
from .mann1816 import Fractal
from .optimize185 import OptimizedConnect, cost
from .phase175 import validate
from .phase18 import NativeArc, SOURCE, native_model, placed

FRESH = Path("examples/phase189/fresh/scenes.jsonl")
METHODS = ("mann", "rrt_opt", "anytime")
SCHEDULE = ((200, 1), (200, 2), (200, 3), (50, 1), (500, 1))
WORKERS = 4
CODE = ("phase1816", "mann1816", "anytime189", "optimize185", "baselines", "phase175",
        "native17", "native_arc175", "intervals", "controller", "yield14", "propagate15",
        "multisplit186", "allpairs188", "boxes187", "witness15", "audit175", "compare13")


def signature():
    return dict(inputs={p.as_posix(): fingerprint(p) for p in (SOURCE, FRESH)},
                code={m: fingerprint(Path("arm7")/(m+".py")) for m in CODE},
                methods=list(METHODS), schedule=list(map(list, SCHEDULE)), workers=WORKERS)


def cases(ms):
    old = [r for r in records(SOURCE) if r["group"] == "blocked"]
    new = records(FRESH) if ms == 200 else []
    items = old+new
    if (len(old) != 72 or len(new) != (96 if ms == 200 else 0)
            or len(set(r["seed"] for r in items)) != len(items)
            or any(r["group"] != "blocked" or not r["fixed_target"] for r in items)):
        raise ValueError("Unexpected development cohort")
    return [(group, item) for group, rows in (("original", old), ("fresh", new)) for item in rows]


class TimedConnect(OptimizedConnect):
    """Record the last on-time improvement, including post-processing."""
    published = stamp = first_stamp = None

    def accept(self, path):
        prev = self.key
        result = super().accept(path)
        if self.key < prev:
            t = self.meter.elapsed
            if t <= self.meter.ms:
                if self.published is None:
                    self.first_stamp = t
                self.published, self.stamp = self.best.copy(), t
        return result


def baseline(arc, target, method, seed, ms):
    arm = arc.arm
    meter = arm.meter = Budget(ms=ms)
    try:
        cls = Fractal if method == "mann" else TimedConnect
        solver = cls(arc, np.asarray(target), np.random.default_rng(seed))
        solver.run()
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    if method == "mann":
        first, stamp, path = solver.first_ms, solver.best_ms, solver.best
    else:
        first, stamp, path = solver.first_stamp, solver.stamp, solver.published
    row = dict(stop=solver.stop, checks=meter.checks, ms=elapsed, first_ms=first, best_ms=stamp)
    if method == "mann":
        row.update(restarts=solver.restarts, children=solver.children,
                   shifts=solver.shifts, solutions=solver.solutions)
        if path is not None:
            raw = solver.raw
            trace = check_path(NativeArc(arm), raw)
            if trace["status"] != "free" or not np.allclose(trace["endpoint"], target, atol=1e-8, rtol=0):
                raise AssertionError("Invalid pre-alignment witness")
            row.update(raw=raw, raw_deg=cost(arm.degrees, raw)[1])
    return row, path


def trial(case, *, repeat, ms):
    group, item = case
    target, seed = item["fixed_target"], item["seed"]+100000000*repeat
    model = native_model(item["robot"], item["scene"])
    arm = placed(item["robot"], item["scene"], target)
    order = list(METHODS)
    np.random.default_rng([seed, 1816]).shuffle(order)
    results = {}
    for method in order:
        arc = CachedArc(arm)
        if method == "anytime":
            result = plan(arc, seed, ms=ms, fixed_target=target)
            if result["target"] != target:
                raise ValueError("Unexpected endpoint")
            path = result["path"]
            row = dict(ms=result["elapsed_ms"], first_ms=result["first_ms"], stop=result["stop"],
                       checks=result["checks"], best_ms=result["events"][-1]["ms"] if path is not None else None)
        else:
            row, path = baseline(arc, target, method, seed, ms)
        row.update(target=target, status="no_plan")
        if path is not None:
            if not 0 <= row["first_ms"] <= row["best_ms"] <= ms:
                raise ValueError("Late incumbent")
            validate(item, method, NativeArc(arm), model, row, path)
        results[method] = row
    return dict(seed=item["seed"], group=group, robot=item["robot"], repeat=repeat,
                budget=ms, results=results)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = dict(settings=signature(), mujoco=mj.__version__, numpy=np.__version__, logs={})
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for ms, repeat in SCHEDULE:
            rows = list(pool.map(partial(trial, repeat=repeat, ms=ms), cases(ms)))
            path = output/f"b{ms}-r{repeat}.jsonl"
            freeze(path, rows)
            cfg["logs"][path.name] = fingerprint(path)
            write_json(output/"config.json", cfg)
            print(path.name, {m: sum("path" in r["results"][m] for r in rows)
                              for m in METHODS}, flush=True)
    if cfg["settings"] != signature():
        raise ValueError("Source changed during evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New directory for the full schedule")
    mode.add_argument("--seed", type=int, help="Single blocked development scene")
    args = parser.parse_args()
    if args.output:
        run(args.output)
    else:
        case = next((c for c in cases(200) if c[1]["seed"] == args.seed), None)
        if case is None:
            parser.error("Expected a blocked development seed")
        print(json.dumps(trial(case, repeat=1, ms=200), indent=2, allow_nan=False))
