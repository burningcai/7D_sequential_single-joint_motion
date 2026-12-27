"""Time-matched online plans and a separate uninterrupted development curve."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from math import isclose
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .anytime189 import CachedArc, plan
from .audit12 import fingerprint, freeze, records, write_json
from .phase175 import validate
from .phase186 import BUDGET, REPEATS, SOURCE, WORKERS, NativeArc, native_model, placed, solve

METHODS = ("multi", "serial", "anytime")
TIMES = (50, 100, 200, 500, 1000, 2000)


def measure(item, arm, model, method, times):
    """Only publish paths completed before a checkpoint. Recheck outside the timer."""
    raw = plan(CachedArc(arm), item["seed"], fixed_target=item.get("fixed_target"),
               ms=times[-1], alternate=method != "serial")
    events = raw["events"]
    verified = {}

    def snapshot(event):
        path = event["path"]
        if path not in verified:
            result = validate(item, method, NativeArc(arm), model, dict(target=raw["target"]), path)
            if (event["commands"] != result["audit"]["commands"]
                    or not isclose(event["upper_deg"], result["audit"]["rotation_deg"], abs_tol=1e-8)):
                raise ValueError("Unexpected normalization of an incumbent")
            verified[path] = result["audit"]
        return dict(event, audit=verified[path])

    first = snapshot(events[0]) if events else None
    checkpoints = {}
    for ms in times:
        event = next((e for e in reversed(events) if e["ms"] <= ms), None)
        checkpoints[str(ms)] = snapshot(event) if event else None
    if any(e["ms"] > times[-1] for e in events):
        raise AssertionError("Late incumbent")
    result = dict(method=method, target=raw["target"], ms=raw["elapsed_ms"], first_ms=raw["first_ms"],
                  checks=raw["checks"], stop=raw["stop"], cells=raw["cells"], updates=len(events),
                  status="verified" if first else raw["stop"], first=first, checkpoints=checkpoints)
    last = checkpoints[str(times[-1])]
    if last:
        result.update(path=last["path"], audit=last["audit"], extra=last["extra"],
                      gap_deg=last["gap_deg"])
    return result


def trial(item, repeat=1, *, curve=False):
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    model = native_model(item["robot"], item["scene"])
    order = ["anytime"] if curve else list(METHODS)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    results = {}
    for method in order:
        if method == "multi":
            results[method] = solve(item, NativeArc(arm), model, BUDGET)
        else:
            results[method] = measure(item, arm, model, method, TIMES if curve else (BUDGET,))
    targets = [v["target"] for v in results.values() if v["target"] is not None]
    if any(g != targets[0] for g in targets):
        raise ValueError("Unmatched IK endpoints")
    return dict(seed=item["seed"], group=item["group"], robot=item["robot"], results=results)


def run(output):
    items = records(SOURCE)
    output.mkdir(parents=True, exist_ok=False)
    logs = {}
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for name, repeat in [(f"r{i}", i) for i in REPEATS]+[("curve", 1)]:
            fn = partial(trial, repeat=repeat, curve=name == "curve")
            rows = list(pool.map(fn, items))
            log = output/f"{name}.jsonl"
            freeze(log, rows)
            logs[log.name] = fingerprint(log)
            print(name, {m: sum(r["results"][m]["status"] == "verified" for r in rows)
                         for m in rows[0]["results"]}, flush=True)
    write_json(output/"config.json", dict(source=fingerprint(SOURCE), logs=logs, ms=BUDGET,
               times=TIMES, workers=WORKERS, methods=METHODS, numpy=np.__version__, mujoco=mj.__version__))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New folder for three 200 ms runs and one curve")
    mode.add_argument("--seed", type=int, help="Plan for a Phase 17.5 development seed")
    parser.add_argument("--ms", type=int, help="Single-query planning deadline in milliseconds")
    args = parser.parse_args()
    if args.seed is not None:
        item = next((r for r in records(SOURCE) if r["seed"] == args.seed), None)
        if not item or (args.ms is not None and args.ms < 1):
            parser.error("Expected a development seed and positive deadline")
        arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
        time_limit = args.ms or BUDGET
        times = tuple(t for t in TIMES if t < time_limit)+(time_limit,)
        result = measure(item, arm, native_model(item["robot"], item["scene"]), "anytime", times)
        print(json.dumps(result, indent=2, allow_nan=False))
    elif args.ms is not None:
        parser.error("--ms requires --seed")
    else:
        run(args.output)
