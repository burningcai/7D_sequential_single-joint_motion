"""Compare one-axis planners on the same native multi-geometry interval checker."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .compare13 import coalesce
from .native17 import STEP, native_model, replay
from .native_arc175 import NativeArc
from .phase14 import mean, propose, summarize
from .propagate15 import Propagation
from .robots17 import ROBOTS
from .sets175 import COUNTS, DATA, placed

METHODS = ("dfs", "rrt", "fixed_any", "warm")


def evaluate(item, method, arc, independent, ms, *, factory=None):
    before = arc.unknown
    row, path = propose(item["seed"], method, arc, ms,
                        Propagation if method == "warm" else factory, item.get("fixed_target"))
    row["unknown"] = arc.unknown-before
    return validate(item, method, arc, independent, row, path)


def validate(item, method, arc, independent, row, path):
    """Recheck the path after search, independently of the planning timer."""
    if path is None:
        return row
    layout = item["scene"]
    commands = coalesce(layout["angles"], path)
    check = check_path(arc, commands)
    if (len(commands) > 32 or check["status"] != "free"
            or not np.allclose(check["endpoint"], row["target"], atol=1e-8, rtol=0.)):
        raise AssertionError(f"Invalid commands for {item['seed']} {method}: {check}")
    row["path"] = commands
    audit = replay(independent, layout, row)
    if audit["status"] != "pass":
        raise AssertionError(f"Dense replay failed for {item['seed']} {method}: {audit}")
    q = list(layout["angles"])
    travel = 0.
    for j, t in commands:
        travel += abs(q[j-1]-t)
        q[j-1] = t
    audit.update(rotation_deg=float(travel), commands=len(commands))
    row.update(status="verified", audit=audit)
    return row


def trial(item, ms, repeat):
    fixed = item.get("fixed_target")
    if (fixed is not None) != (item["group"] == "blocked"):
        raise ValueError("Mismatched task and endpoint")
    arc = NativeArc(placed(item["robot"], item["scene"], fixed))
    independent = native_model(item["robot"], item["scene"])
    order = list(METHODS)
    np.random.default_rng(item["seed"]+100000000*repeat).shuffle(order)
    results = {k: evaluate(item, k, arc, independent, ms) for k in order}
    goals = [r["target"] for r in results.values() if r["target"] is not None]
    if any(g != goals[0] for g in goals):
        raise AssertionError("Different endpoints")
    if fixed is not None and results["dfs"]["status"] == "verified":
        raise AssertionError("Unexpected direct solution in blocked group")
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=results)


def report(rows):
    stats = summarize(rows)["methods"]
    for k, s in stats.items():
        s["unknown_edges"] = sum(r["results"][k]["unknown"] for r in rows)
    pairs = {}
    for k in ("rrt", "fixed_any"):
        common = [r["results"] for r in rows if all(
            r["results"][m]["status"] == "verified" for m in (k, "warm"))]
        pairs[k] = dict(both=len(common), means={
            m: {key: mean([r[m]["audit"] for r in common], key)
                for key in ("commands", "rotation_deg")} for m in (k, "warm")})
    return dict(count=len(rows), methods=stats, paired_with_warm=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"dev.jsonl")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--view", action="store_true")
    p.add_argument("--method", choices=METHODS)
    args = p.parse_args()
    if not np.isfinite(args.ms) or args.ms <= 0 or min(args.repeat, args.workers) < 1:
        p.error("Expected positive budgets and repeat index")
    items = records(args.input)
    if args.seed is not None:
        item = next((i for i in items if i["seed"] == args.seed), None)
        if item is None:
            p.error("Unknown seed")
        arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
        independent = native_model(item["robot"], item["scene"])
        result = evaluate(item, args.method or "warm", NativeArc(arm), independent, args.ms)
        print(json.dumps(dict(seed=args.seed, robot=item["robot"], **result),
                         allow_nan=False, indent=2), flush=True)
        if args.view and result["status"] == "verified":
            from .demo import playback
            # Menagerie collision shapes normally live in hidden viewer group 3.
            for g, body in enumerate(arm.model.geom_bodyid):
                arm.model.geom_group[g] = 0
                if arm.model.body(body).name.startswith("obstacle"):
                    arm.model.geom_rgba[g] = (.95, .26, .14, .8)
                elif body:
                    arm.model.geom_rgba[g] = (.35, .64, .85, 1.) if body % 2 else (.82, .9, .95, 1.)
            with playback(arm, True, mark_goal=True) as frame:
                arm.execute(result["path"], frame)
        return
    if args.method or args.view:
        p.error("--method and --view require --seed")
    if (len(items) != len(ROBOTS)*sum(COUNTS.values())
            or len({r["seed"] for r in items}) != len(items)
            or any(sum(r["robot"] == n and r["group"] == g for r in items) != c
                   for n in ROBOTS for g, c in COUNTS.items())):
        p.error("Expected a complete Phase 17.5 suite")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(trial, ms=args.ms, repeat=args.repeat), items))
    freeze(args.output/"episodes.jsonl", rows)
    stats = {n: {g: report([r for r in rows if r["group"] == g and (n == "all" or r["robot"] == n)])
                 for g in COUNTS} for n in (*ROBOTS, "all")}
    write_json(args.output/"metrics.json", dict(ms=args.ms, repeat=args.repeat, workers=args.workers,
               step_deg=STEP, resolution_deg=1e-5, epsilon_deg=.5, sha256=fingerprint(args.input),
               mujoco=mj.__version__, numpy=np.__version__, results=stats))
    for name, groups in stats.items():
        for group, values in groups.items():
            print(name, group, {k: values["methods"][k]["verified"] for k in METHODS})


if __name__ == "__main__":
    main()
