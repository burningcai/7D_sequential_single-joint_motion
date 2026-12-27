"""Paired IK scheduling experiments. No holdout inputs or saved solutions."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import isclose
from pathlib import Path

import mujoco
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .multi1810 import CachedArc, FOLLOWUP, LIMIT, METHODS, SLICE_MS, plan
from .phase189 import BUDGET, REPEATS, SOURCE, WORKERS, NativeArc, native_model, placed, validate
from .sets175 import ROBOTS, generate

BASE = 32000000
FOLLOWUP_BASE = 33000000
PER_ROBOT = 64
DATA = Path("examples/phase1810")
SOLVERS = ("multi1810", "phase1810", "anytime189", "multisplit186", "allpairs188",
           "boxes187", "propagate15", "yield14", "native_arc175", "ik", "sets175", "phase175")


def settings(followup=False):
    return dict(ms=BUDGET, methods=list(FOLLOWUP if followup else METHODS),
                repeats=list(REPEATS), workers=WORKERS, base=FOLLOWUP_BASE if followup else BASE,
                per_robot=PER_ROBOT, attempts=LIMIT, slice_ms=SLICE_MS,
                dev=fingerprint(SOURCE), numpy=np.__version__, mujoco=mujoco.__version__,
                code={k: fingerprint(Path("arm7")/(k+".py")) for k in SOLVERS})


def summarize_query(item, result, arc, independent, checked):
    events = result.pop("events")
    path = result.pop("path")
    result["updates"] = len(events)
    if not events:
        result["status"] = result["stop"]
        return result

    def audit(e):
        key = e["target"], e["path"]
        if key not in checked:
            row = validate(item, result["method"], arc, independent, dict(target=e["target"]), e["path"])
            checked[key] = row["audit"]
        a = checked[key]
        if (a["commands"] != e["commands"] or not isclose(a["rotation_deg"], e["rotation_deg"],
                                                         abs_tol=1e-7, rel_tol=0.)):
            raise ValueError("Path changed in validation")
        return a

    for a, b in zip(events, events[1:]):
        if b["ms"] < a["ms"] or (b["commands"], b["rotation_deg"]) >= (a["commands"], a["rotation_deg"]):
            raise ValueError("Nonmonotone event trace")
    first, best = events[0], events[-1]
    result.update(status="verified", path=path, audit=audit(best), attempt=best["attempt"],
                  extra=best["extra"], stage=best["stage"], best_ms=best["ms"],
                  first=dict(**first, audit=audit(first)))
    return result


def trial(item, repeat, methods=METHODS):
    fixed = item.get("fixed_target")
    arm = placed(item["robot"], item["scene"], fixed)
    # Fixed tasks all dispatch to exactly the same previous solver. Run it once.
    order = ["joint64"] if fixed is not None else list(methods)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    raw = {}
    for method in order:
        raw[method] = plan(CachedArc(arm), item["seed"], ms=BUDGET, method=method, fixed_target=fixed)
    first = [v["first_target"] for v in raw.values() if v["first_target"] is not None]
    if first and any(q != first[0] for q in first):
        raise ValueError("Different first IK endpoints")
    arc, independent, checked = NativeArc(arm), native_model(item["robot"], item["scene"]), {}
    results = {m: summarize_query(item, r, arc, independent, checked) for m, r in raw.items()}
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=results)


def run(folder, followup=False):
    folder.mkdir(parents=True, exist_ok=False)
    signature = settings(followup)
    methods = signature["methods"]
    write_json(folder/"settings.json", signature)
    files = ["settings.json", "fresh.jsonl"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks = [pool.submit(generate, name, "position", PER_ROBOT, base=signature["base"])
                 for name in ROBOTS]
        fresh = [r for task in tasks for r in task.result()]
        items = records(SOURCE)+fresh
        if len({i["seed"] for i in items}) != len(items):
            raise ValueError("Repeated scene seed")
        freeze(folder/"fresh.jsonl", fresh)
        groups = {"fresh": fresh} if followup else {"dev": records(SOURCE), "fresh": fresh}
        for repeat in REPEATS:
            for cohort, group in groups.items():
                rows = list(pool.map(partial(trial, repeat=repeat, methods=methods), group))
                log = f"{cohort}{repeat}.jsonl"
                freeze(folder/log, rows)
                files.append(log)
                print(log, {m: sum(r["results"][m]["status"] == "verified"
                                   for r in rows if r["group"] == "position") for m in methods},
                      "fixed", sum(r["group"] == "blocked" and r["results"]["joint64"]["status"] == "verified"
                                   for r in rows), flush=True)
    if settings(followup) != signature:
        raise ValueError("Solver or inputs changed during run")
    write_json(folder/"config.json", {name: fingerprint(folder/name) for name in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New folder for a full paired experiment")
    mode.add_argument("--seed", type=int, help="One Phase 17.5 development query")
    p.add_argument("--ms", type=float, default=BUDGET)
    p.add_argument("--method", choices=(*METHODS, "guard64"), default="guard64")
    p.add_argument("--followup", action="store_true", help="Run the separate guard64 comparison")
    args = p.parse_args()
    if args.output:
        if args.method != "guard64" or args.ms != BUDGET:
            p.error("The paired experiment uses a fixed protocol")
        run(args.output, args.followup)
    else:
        if args.followup:
            p.error("--followup requires --output")
        item = next((i for i in records(SOURCE) if i["seed"] == args.seed), None)
        if not item:
            p.error("Unknown Phase 17.5 development query")
        arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
        raw = plan(CachedArc(arm), args.seed, ms=args.ms, method=args.method,
                   fixed_target=item.get("fixed_target"))
        row = summarize_query(item, raw, NativeArc(arm), native_model(item["robot"], item["scene"]), {})
        print(json.dumps(row, indent=2, allow_nan=False))
