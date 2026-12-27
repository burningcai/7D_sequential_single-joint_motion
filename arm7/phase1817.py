"""Matched development ablation: add only RRT's angle refinement to Mann realignment."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .anytime189 import CachedArc, plan
from .audit12 import fingerprint, freeze, write_json
from .audit175 import check_path
from .baselines import Budget, Exhausted
from .compare13 import coalesce
from .mann1816 import Fractal, realign
from .optimize185 import OptimizedConnect, cost
from .phase175 import validate
from .phase1816 import (NativeArc, SCHEDULE, WORKERS, baseline, cases, native_model,
                        placed, signature as previous_signature)

METHODS = ("mann", "refined", "anytime")


def signature():
    cfg = previous_signature()
    cfg["code"]["phase1817"] = fingerprint(Path(__file__))
    cfg["methods"] = list(METHODS)
    return cfg


class AngleOnly(OptimizedConnect):
    """Reuse refine() and its edge checks. Never grow trees or reorder a window."""

    def __init__(self, arc, target, rng, publish):
        super().__init__(arc, target, rng)
        self.publish = publish

    def accept(self, path):
        candidate = coalesce(self.start, path)
        self.meter.tick()
        self.publish(candidate)
        return candidate

    def shorten(self, path):
        # refine() calls this hook when a zero displacement removes a command.
        return path


class Refined(Fractal):
    def __init__(self, arc, target, rng):
        super().__init__(arc, target, rng)
        self.local = AngleOnly(arc, target, rng, self.accept)
        self.aligned = self.input_path = None
        self.calls = self.improvements = 0
        self.refine_ms = 0.

    def accept(self, path):
        old = self.key
        super().accept(path)
        if self.key < old:
            self.input_path = self.aligned if self.aligned is not None else self.best
            if self.aligned is not None:
                self.improvements += 1

    def run(self):
        try:
            while True:
                self.meter.tick()
                self.restarts += 1
                path = self.route(self.start, self.goal)
                if path is None:
                    continue
                self.solutions += 1
                self.before = path
                self.accept(path)
                aligned = realign(self.start, path, self.rng, self.free, self.shifted)
                if self.best is not None and len(self.best) == np.count_nonzero(self.start != self.goal):
                    self.stop = "direct"
                    break
                # Each completed alignment is eligible, including non-incumbents.
                self.aligned = aligned
                self.calls += 1
                start_ms = self.meter.elapsed
                try:
                    self.local.refine(aligned)
                finally:
                    self.refine_ms += self.meter.elapsed-start_ms
                    self.aligned = None
        except Exhausted as exc:
            self.stop = str(exc)
        return self.best


def refined(arc, target, seed, ms):
    arm = arc.arm
    meter = arm.meter = Budget(ms=ms)
    try:
        solver = Refined(arc, np.asarray(target), np.random.default_rng(seed))
        path = solver.run()
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    row = dict(stop=solver.stop, ms=elapsed, checks=meter.checks, first_ms=solver.first_ms,
               best_ms=solver.best_ms, restarts=solver.restarts, solutions=solver.solutions,
               shifts=solver.shifts, calls=solver.calls, tweaks=solver.local.tweaks,
               improvements=solver.improvements, refine_ms=solver.refine_ms)
    if path is not None:
        before = solver.input_path
        trace = check_path(NativeArc(arm), before)
        if trace["status"] != "free" or not np.allclose(trace["endpoint"], target, atol=1e-8, rtol=0):
            raise AssertionError("Invalid local input")
        row.update(before=before, before_deg=cost(arm.degrees, before)[1])
    return row, path


def trial(case, *, repeat, ms):
    group, item = case
    target, seed = item["fixed_target"], item["seed"]+100000000*repeat
    model = native_model(item["robot"], item["scene"])
    arm = placed(item["robot"], item["scene"], target)
    order = list(METHODS)
    np.random.default_rng([seed, 1817]).shuffle(order)
    results = {}
    for method in order:
        arc = CachedArc(arm)
        if method == "anytime":
            result = plan(arc, seed, ms=ms, fixed_target=target)
            if result["target"] != target:
                raise ValueError("Unexpected endpoint")
            path = result["path"]
            row = dict(ms=result["elapsed_ms"], first_ms=result["first_ms"], stop=result["stop"],
                       checks=result["checks"], best_ms=result["events"][-1]["ms"] if path else None)
        elif method == "mann":
            row, path = baseline(arc, target, method, seed, ms)
        else:
            row, path = refined(arc, target, seed, ms)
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
