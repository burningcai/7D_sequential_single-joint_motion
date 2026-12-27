"""Development-only comparison of one and two extra commands with optimized RRT."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .multisplit186 import MultiSplit
from .phase175 import evaluate
from .phase18 import NativeArc, SOURCE, native_model, placed
from .phase185 import BUDGET, REPEATS, WORKERS, optimize
from .report18 import won

METHODS = ("warm", "multi", "rrt_opt")
SHARE = .65


def pattern(start, goal, path):
    active = set((np.flatnonzero(abs(np.asarray(start)-goal) > 1e-10)+1).tolist())
    counts = Counter(j for j, _ in path)
    extra = len(path)-len(active)
    if not active <= counts.keys() or not 0 <= extra <= 2:
        raise ValueError("Unexpected command count")
    if extra < 2:
        return extra, "one" if extra else "direct"
    if counts.keys()-active:
        return extra, "park"
    return extra, "same_axis" if 3 in counts.values() else "two_axes"


def solve(item, arc, independent, ms):
    search = None

    def build(*args):
        nonlocal search
        search = MultiSplit(*args, share=SHARE)
        return search

    row = evaluate(item, "multi", arc, independent, ms, factory=build)
    if search is not None:
        row.update(single_stop=search.single_stop, switch_ms=search.switch_ms)
        d = search.double
        if d is not None:
            row.update(pairs=d.attempts, refinements=d.refinements, skipped=d.skipped)
    if won(row):
        extra, kind = pattern(item["scene"]["angles"], row["target"], row["path"])
        row.update(extra=extra, pattern=kind)
    return row


def trial(item, repeat=1):
    arc = NativeArc(placed(item["robot"], item["scene"], item.get("fixed_target")))
    independent = native_model(item["robot"], item["scene"])
    order = list(METHODS)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    results = {}
    for method in order:
        if method == "multi":
            row = solve(item, arc, independent, BUDGET)
        elif method == "rrt_opt":
            _, row = optimize(item, arc, independent, BUDGET)
        else:
            row = evaluate(item, method, arc, independent, BUDGET)
        if won(row) and row["first_ms"] > BUDGET:
            raise AssertionError("Late first solution")
        results[method] = row
    goals = [r["target"] for r in results.values() if r["target"] is not None]
    if any(q != goals[0] for q in goals):
        raise ValueError("Unmatched endpoints")
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=results)


def run(output):
    items = records(SOURCE)
    output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for repeat in REPEATS:
            rows = list(pool.map(partial(trial, repeat=repeat), items))
            folder = output/f"r{repeat}"
            log = folder/"episodes.jsonl"
            freeze(log, rows)
            write_json(folder/"config.json", dict(input_sha256=fingerprint(SOURCE), repeat=repeat,
                       ms=BUDGET, workers=WORKERS, methods=METHODS, share=SHARE,
                       numpy=np.__version__, mujoco=mj.__version__, log_sha256=fingerprint(log)))
            for group in ("position", "blocked"):
                print(repeat, group, {m: sum(won(r["results"][m]) for r in rows if r["group"] == group)
                                      for m in METHODS}, flush=True)


def inspect(item, view):
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    result = solve(item, NativeArc(arm), native_model(item["robot"], item["scene"]), BUDGET)
    print(json.dumps(result, indent=2, allow_nan=False))
    if view and won(result):
        from .demo import playback
        for g, body in enumerate(arm.model.geom_bodyid):
            arm.model.geom_group[g] = 0
            if arm.model.body(body).name.startswith("obstacle"):
                arm.model.geom_rgba[g] = (.95, .26, .14, .8)
            elif body:
                arm.model.geom_rgba[g] = (.35, .64, .85, 1.) if body % 2 else (.82, .9, .95, 1.)
        with playback(arm, True, mark_goal=True) as frame:
            arm.execute(result["path"], frame)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New folder for three development repetitions")
    mode.add_argument("--seed", type=int, help="Phase 17.5 development seed")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if args.seed is not None:
        item = next((r for r in records(SOURCE) if r["seed"] == args.seed), None)
        if item is None:
            p.error("Unknown development seed")
        inspect(item, args.view)
    elif args.view:
        p.error("--view requires --seed")
    else:
        run(args.output)
