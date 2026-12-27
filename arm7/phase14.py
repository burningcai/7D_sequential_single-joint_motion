"""Time-matched planning and replay on frozen development groups."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import DATA, Verifier, fingerprint, freeze, records, write_json
from .baselines import Budget, Exhausted, connect, detour
from .compare13 import coalesce
from .env import ReachEnv
from .ik import IKSolver
from .intervals import ArcChecker
from .phase13 import GROUPS
from .yield14 import YieldSearch

VARIANTS = {"fixed_any": dict(fixed=True), "first": dict(first_only=True),
            "no_layer": dict(layers=False), "any": {}}
METHODS = ("rrt", "detour", *VARIANTS)
SOURCES = {g: DATA/(g+".jsonl") for g in GROUPS}
SOURCES["fresh"] = Path("examples/phase14/fresh.jsonl")


def init(options, resolution=.005):
    global args, env, arc, verifier
    args = options
    env = ReachEnv(hybrid=True, multi=True)
    arc = ArcChecker(env.scene, resolution=resolution)
    verifier = Verifier()


def evaluate(item, method, *, search_factory=None):
    env.reset(seed=item["seed"], options=item["scene"])
    return evaluate_scene(item, method, arc, verifier, args.ms, search_factory=search_factory)


def evaluate_scene(item, method, arc, verifier, ms, *, search_factory=None, fixed_target=None):
    """Compare planners on an already placed scene, with a separate replay model."""
    row, path = propose(item["seed"], method, arc, ms, search_factory, fixed_target)
    if path is not None:
        layout = item["scene"]
        commands = coalesce(layout["angles"], path)
        q = arc.arm.data.qpos.copy()
        certified = True
        for j, t in commands:
            if not arc.can_execute_from(q, j, t):
                certified = False
            q[j-1] = math.radians(t)
        endpoint = bool(np.allclose(np.rad2deg(q), row["target"], atol=1e-8, rtol=0.))
        audit = verifier.replay(layout, commands, clearance=False)
        ok = certified and endpoint and audit["success"]
        row.update(path=commands, raw_count=len(path), audit=audit, certified=certified,
                   endpoint=endpoint, status="verified" if ok else "rejected")
    return row


def propose(seed, method, arc, ms, search_factory=None, fixed_target=None, *, rrt_factory=None):
    """Timed search only. Callers must independently validate every returned path."""
    arm = arc.arm
    nodes, queries = arc.nodes, arc.queries
    meter = Budget(ms=ms)
    arm.meter = meter
    path = move = search = target = first_ms = None
    try:
        rng = np.random.default_rng(seed)
        ik = IKSolver(arm, edge_check=arc.can_execute_from)
        target = (next((q for _, q in ik.candidates(rng)), None) if fixed_target is None
                  else np.asarray(fixed_target, float))
        if target is None:
            stop = "no_endpoint"
        elif rrt_factory is not None:
            optimizer = rrt_factory(arc, target, rng)
            path = optimizer.run()
            stop, first_ms = optimizer.stop, optimizer.first_ms
        elif search_factory is not None or method in VARIANTS:
            search = (search_factory(arc, target) if search_factory is not None
                      else YieldSearch(arc, target, **VARIANTS[method]))
            path = search.run()
            stop, move, first_ms = search.stop, search.move, search.first_ms
        else:
            if method == "rrt":
                path = connect(arm, target, rng, edge_check=arc.can_execute_from)
            elif method in ("dfs", "detour"):
                path = ik.order(target)
                if path is None and method == "detour":
                    path = detour(ik, target)
            else:
                raise ValueError(f"Unknown planner {method}")
            meter.tick()
            stop = "returned" if path is not None else "no_plan"
            if path is not None:
                first_ms = meter.elapsed
    except Exhausted as exc:
        path, stop = None, str(exc)
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    row = dict(method=method, stop=stop, first_ms=first_ms, ms=elapsed,
               checks=meter.checks, nodes=meter.nodes, arc_nodes=arc.nodes-nodes,
               distance_queries=arc.queries-queries, attempts=meter.attempts,
               target=target.tolist() if target is not None else None, move=move,
               status=stop if path is None else "proposed")
    if search:
        row.update(bridges=search.bridges, trials=search.trials, layers=search.layers)
    return row, path


def trial(item):
    order = list(args.methods)
    np.random.default_rng(item["seed"]+args.repeat*100000000).shuffle(order)
    results = {k: evaluate(item, k) for k in order}
    goals = [r["target"] for r in results.values() if r["target"] is not None]
    if any(goal != goals[0] for goal in goals):
        raise RuntimeError("IK endpoints differ")
    return dict(seed=item["seed"], results=results)


def mean(rows, key):
    return float(np.mean([r[key] for r in rows])) if rows else None


def summarize(rows):
    summary = {}
    for k in rows[0]["results"]:
        data = [r["results"][k] for r in rows]
        wins = [r for r in data if r["status"] == "verified"]
        moves = [r["move"] for r in wins if r["move"]]
        summary[k] = dict(status=dict(Counter(r["status"] for r in data)),
                          stop=dict(Counter(r["stop"] for r in data)), verified=len(wins),
                          mean_ms=mean(data, "ms"), first_solution_ms=mean(wins, "first_ms"),
                          mean_checks=mean(data, "checks"), mean_distance_queries=mean(data, "distance_queries"),
                          mean_commands=mean([r["audit"] for r in wins], "commands"),
                          mean_deg=mean([r["audit"] for r in wins], "rotation_deg"),
                          moves=len(moves), mid=sum(m["insert"] > 1 for m in moves),
                          splits=sum(m["extra_deg"] == 0 for m in moves))
    pairs = {}
    if "any" in summary:
        for k in summary.keys()-{"any"}:
            names = [k, "any"]
            common = [r for r in rows if all(r["results"][m]["status"] == "verified" for m in names)]
            pairs[k] = dict(both=len(common), only_any=summary["any"]["verified"]-len(common),
                            only_other=summary[k]["verified"]-len(common),
                            means={m: {key: mean([r["results"][m]["audit"] for r in common], key)
                                       for key in ("commands", "rotation_deg", "motion_s")} for m in names})
    return dict(count=len(rows), methods=summary, paired_with_any=pairs)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, help="Run a full comparison into a new directory")
    p.add_argument("--seed", type=int, default=11000074)
    p.add_argument("--method", choices=METHODS, default="any", help="Single scene method")
    p.add_argument("--view", action="store_true")
    p.add_argument("--methods", nargs="+", choices=METHODS, default=METHODS)
    p.add_argument("--groups", nargs="+", choices=tuple(SOURCES), default=GROUPS)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--repeat", type=int, default=1, help="Controls method order only")
    p.add_argument("--workers", type=int, default=4)
    options = p.parse_args()
    if (not math.isfinite(options.ms) or options.ms <= 0 or min(options.workers, options.repeat) < 1
            or len(set(options.methods)) != len(options.methods)
            or len(set(options.groups)) != len(options.groups)):
        p.error("Use positive budgets and unique methods/groups")
    if options.output is None:
        init(options)
        item = next((r for source in SOURCES.values() for r in records(source)
                     if r["seed"] == options.seed), None)
        if item is None:
            p.error("Choose a seed in a development group")
        row = evaluate(item, options.method)
        print(json.dumps(dict(seed=options.seed, **row), indent=2, allow_nan=False), flush=True)
        if options.view and row["status"] == "verified":
            from .demo import playback
            with playback(env.arm, True) as frame:
                env.arm.execute(row["path"], frame)
        return
    if options.view:
        p.error("--view requires a single scene")
    root = options.output
    root.mkdir(parents=True, exist_ok=False)
    results = {}
    with ProcessPoolExecutor(options.workers, initializer=init, initargs=(options,)) as pool:
        for group in options.groups:
            source = SOURCES[group]
            rows = list(pool.map(trial, records(source)))
            freeze(root/(group+".jsonl"), rows)
            report = summarize(rows)
            results[group] = dict(sha256=fingerprint(source), **report)
            print(group, {k: v["verified"] for k, v in report["methods"].items()}, flush=True)
    config = dict(vars(options), output=str(root), numpy=np.__version__, mujoco=mj.__version__,
                  verify_deg=.009, resolution_deg=.005)
    write_json(root/"metrics.json", dict(config=config, report=results))


if __name__ == "__main__":
    main()
