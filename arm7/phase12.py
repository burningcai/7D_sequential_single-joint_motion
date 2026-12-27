"""Budgeted, paired planning experiments. Auditing never consumes planner budget."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path
import platform
from time import perf_counter

import mujoco as mj
import numpy as np

from .audit12 import DEV, Verifier, fingerprint, records, write_json
from .baselines import Budget, Exhausted, plan
from .controller import MODEL
from .env import ReachEnv
from .ik import IKSolver

METHODS = ("fixed", "ik1", "ik8", "ik16", "ik32", "ik64", "astar", "rrt",
           "detour", "geometric", "learned", "phase10", "refine", "combined")


def initialize(options):
    global args, env, verifier, network, temperature
    args = options
    network, temperature = None, .35
    env = ReachEnv(hybrid=True, multi=True, clearance=True, history=True, arc=True)
    neural = set(args.methods).intersection(("learned", "phase10", "combined", "refine"))
    if not args.sweep and (neural or "geometric" in args.methods):
        import torch
        from .ppo import open_policy
        from .beam import BeamPolicy
        torch.set_num_threads(1)
        if neural:
            _, agent, temperature = open_policy("examples/phase10/student.pt")
            network = agent.model
        env.reset(seed=0)
        BeamPolicy(env, network, depth=1).plan()
    env.arm.model.opt.timestep = args.step/env.arm.speed
    verifier = Verifier()


def measured(method, item, kind):
    seed, layout = item["seed"], item["scene"]
    env.reset(seed=seed, options=layout)
    meter = Budget(args.checks if kind == "checks" else None, args.ms if kind == "time" else None)
    env.arm.meter = meter
    path = None
    try:
        path = plan(env, method, seed, network, temperature)
        meter.tick()
        status = "no_plan" if path is None else "proposed"
    except Exhausted as exc:
        path = None
        status = str(exc)
    finally:
        elapsed = meter.elapsed
        env.arm.meter = None
    start = perf_counter()
    audit = None
    if path is not None:
        audit = verifier.replay(layout, path, args.verify)
        status = ("verified" if audit["success"] else
                  "contact" if audit["hit"] else "goal_miss")
    return dict(method=method, budget=kind, status=status, planning_ms=elapsed,
                checks=meter.checks, nodes=meter.nodes, attempts=meter.attempts,
                endpoints=meter.endpoints, path=path, audit=audit,
                audit_ms=(perf_counter()-start)*1000)


def sweep(item):
    """Every smaller restart budget is a prefix of the same deterministic stream."""
    seed, layout = item["seed"], item["scene"]
    env.reset(seed=seed, options=layout)
    meter = Budget()
    env.arm.meter = meter
    first = win = path = None
    try:
        ik = IKSolver(env.arm)
        for index, target in ik.candidates(np.random.default_rng(seed), 64):
            first = first or index
            path = ik.order(target)
            if path is not None:
                win = index
                break
    finally:
        elapsed = meter.elapsed
        env.arm.meter = None
    audit = verifier.replay(layout, path, args.verify) if path is not None else None
    return dict(seed=seed, first=first, win=win, path=path, audit=audit,
                checks=meter.checks, nodes=meter.nodes, planning_ms=elapsed)


def run(item):
    if args.sweep:
        return sweep(item)
    jobs = [(m, b) for m in args.methods for b in args.budgets]
    np.random.default_rng(item["seed"]).shuffle(jobs)
    return dict(seed=item["seed"], results=[measured(m, item, b) for m, b in jobs])


def describe(rows, key):
    if not rows:
        return None
    x = [r[key] for r in rows]
    return dict(mean=float(np.mean(x)), median=float(np.median(x)), p95=float(np.percentile(x, 95)))


def summarize(results, options):
    if options.sweep:
        counts = {}
        for k in (1, 8, 16, 32, 64):
            found = [r for r in results if r["win"] and r["win"] <= k]
            missing = sum(not r["first"] or r["first"] > k for r in results)
            counts[k] = dict(found=len(found), verified=sum(r["audit"]["success"] for r in found),
                             no_endpoint=missing, order_failed=len(results)-len(found)-missing)
        return counts
    report = {}
    for kind in options.budgets:
        report[kind] = {}
        for method in options.methods:
            rows = [r for group in results for r in group["results"]
                    if r["method"] == method and r["budget"] == kind]
            wins = [r["audit"] for r in rows if r["status"] == "verified"]
            report[kind][method] = dict(
                statuses=dict(Counter(r["status"] for r in rows)), verified=len(wins),
                at_40mm=sum(r["audit"] is not None and not r["audit"]["hit"]
                            and r["audit"]["error_mm"] <= 40 for r in rows),
                cost={k: describe(rows, k) for k in ("planning_ms", "checks", "nodes", "audit_ms")},
                successes={k: describe(wins, k) for k in ("commands", "switches", "rotation_deg",
                                                        "motion_s", "clearance_mm", "error_mm")})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DEV)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--count", type=int)
    p.add_argument("--step", type=float, default=.09)
    p.add_argument("--verify", type=float, default=.009)
    p.add_argument("--checks", type=int, default=30000)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--budgets", nargs="+", choices=["time", "checks"], default=["time", "checks"])
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--sweep", action="store_true", help="Uncapped IK restart diagnostic")
    options = p.parse_args()
    rows = records(options.input)
    if (not rows or len(set(r["seed"] for r in rows)) != len(rows)
            or options.count is not None and not 0 < options.count <= len(rows)
            or len(set(options.methods)) != len(options.methods)
            or len(set(options.budgets)) != len(options.budgets)
            or not 0 < options.verify <= options.step <= .9 or not math.isfinite(options.ms)
            or min(options.workers, options.ms, options.checks) <= 0):
        p.error("Check unique scenes, modes, positive budgets and 0 < verify <= step <= 0.9")
    rows = rows[:options.count]
    options.output.mkdir(parents=True, exist_ok=False)
    config = dict(vars(options), input=str(options.input), output=str(options.output),
                  count=len(rows), sha256=fingerprint(options.input), model=fingerprint(MODEL),
                  python=platform.python_version(), numpy=np.__version__, mujoco=mj.__version__)
    write_json(options.output/"config.json", config)
    results = []
    with ProcessPoolExecutor(options.workers, initializer=initialize, initargs=(options,)) as pool, (
            options.output/"episodes.jsonl").open("w", encoding="utf8") as out:
        for i, row in enumerate(pool.map(run, rows), 1):
            out.write(json.dumps(row, allow_nan=False)+"\n")
            results.append(row)
            if i % 25 == 0 or i == len(rows):
                print(i, "/", len(rows), flush=True)
                out.flush()
    write_json(options.output/"metrics.json", dict(config=config, report=summarize(results, options)))


if __name__ == "__main__":
    main()
