"""Phase 18.11 paired sparse-IK experiment, development position tasks only."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco
import numpy as np

from .phase1810 import (BUDGET, PER_ROBOT, REPEATS, ROBOTS, SOLVERS, SOURCE, WORKERS,
                        NativeArc, fingerprint, freeze, generate, native_model, placed, records,
                        summarize_query, write_json)
from .sparse1811 import CachedArc, METHODS, plan, small_supports

BASE = 34000000
DATA = Path("examples/phase1811")


def settings():
    return dict(ms=BUDGET, repeats=REPEATS, methods=METHODS, base=BASE, per_robot=PER_ROBOT,
                workers=WORKERS, dev=fingerprint(SOURCE), numpy=np.__version__,
                mujoco=mujoco.__version__, code={k: fingerprint(Path("arm7")/(k+".py"))
                for k in (*SOLVERS, "phase1811", "sparse1811", "sets17", "native17")})


def dev():
    return [r for r in records(SOURCE) if r["group"] == "position"]


def trial(item, repeat, methods=METHODS, ms=BUDGET):
    if item["group"] != "position" or "fixed_target" in item:
        raise ValueError("Cannot change the endpoint of a fixed task")
    arm = placed(item["robot"], item["scene"])
    order = list(methods)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    raw = {}
    for method in order:
        raw[method] = plan(CachedArc(arm), item["seed"], method=method, ms=ms)
    # The offline check is never used to initialize a planner. In the sparse
    # variants the same calculation, including time spent on it, is online.
    lower, masks = small_supports(arm)
    independent = native_model(item["robot"], item["scene"])
    arc, checked = NativeArc(arm), {}
    results = {}
    for method, r in raw.items():
        if r.get("lower") not in (None, lower):
            raise ValueError("Online and offline lower bounds disagree")
        if r["events"] and r["events"][-1]["commands"] < lower:
            raise ValueError("Path contradicts geometric bound")
        results[method] = summarize_query(item, r, arc, independent, checked)
    return dict(seed=item["seed"], robot=item["robot"], group="position", lower=lower,
                possible_small_masks=[[j+1 for j in mask] for mask in masks], results=results)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    cfg = settings()
    write_json(folder/"settings.json", cfg)
    files = ["settings.json", "fresh.jsonl"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(generate, name, "position", PER_ROBOT, base=BASE) for name in ROBOTS]
        fresh = [item for f in futures for item in f.result()]
        if len({r["seed"] for r in fresh+dev()}) != len(fresh)+len(dev()):
            raise ValueError("Repeated seed")
        freeze(folder/"fresh.jsonl", fresh)
        for rep in REPEATS:
            for group, items in (("dev", dev()), ("fresh", fresh)):
                rows = list(pool.map(partial(trial, repeat=rep), items))
                log = f"{group}{rep}.jsonl"
                files.append(log)
                freeze(folder/log, rows)
                print(log, flush=True)
                for m in METHODS:
                    wins = [r["results"][m] for r in rows if r["results"][m]["status"] == "verified"]
                    print(m, len(wins), "verified, mean commands",
                          round(float(np.mean([len(r["path"]) for r in wins])), 3), flush=True)
    if settings() != cfg:
        raise ValueError("Protocol changed during experiment")
    write_json(folder/"config.json", {k: fingerprint(folder/k) for k in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    p.add_argument("--ms", type=float, default=BUDGET)
    p.add_argument("--method", choices=METHODS, default="sparse")
    args = p.parse_args()
    if args.output:
        if args.ms != BUDGET or args.method != "sparse":
            p.error("Paired runs have a fixed budget and methods")
        run(args.output)
    else:
        item = next((r for r in dev() if r["seed"] == args.seed), None)
        if item is None:
            p.error("Expected a Phase 17.5 development position seed")
        print(json.dumps(trial(item, 1, (args.method,), args.ms), indent=2, allow_nan=False))
