"""Phase 13 diagnostics. Run from workspace root. All angles exposed by the CLI are degrees."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
import math
from pathlib import Path
from time import perf_counter

import mujoco as mj
import numpy as np

from .audit12 import DATA, DEV, Verifier, fingerprint, freeze, records, write_json
from .baselines import Budget, Exhausted, plan
from .env import ReachEnv
from .intervals import ArcChecker, reachable

GROUPS = ("standard", "hard", "narrow", "dense")


def init(options):
    global env, verifier, args, arc
    args = options
    env = ReachEnv(hybrid=True, multi=True)
    env.arm.model.opt.timestep = .09/env.arm.speed
    verifier = Verifier()
    arc = ArcChecker(env.scene, resolution=args.resolution, margin=args.margin_mm/1000)


def replay(path, interval):
    arm = env.arm
    q = arm.data.qpos.copy()
    nodes, queries = arc.nodes, arc.queries
    counts = Budget()
    arm.meter = counts
    outcome = dict(status="free")
    try:
        for i, (joint, target) in enumerate(path, 1):
            if interval:
                result = arc.check(q, joint, target)
                if not result.free:
                    outcome = dict(command=i, joint=joint, **asdict(result))
                    break
            elif not arm.can_execute_from(q, joint, target):
                outcome = dict(status="contact", command=i, joint=joint)
                break
            q[joint-1] = math.radians(target)
    finally:
        elapsed = counts.elapsed
        arm.meter = None
    return dict(**outcome, ms=elapsed, checks=counts.checks, nodes=arc.nodes-nodes,
                distance_queries=arc.queries-queries)


def history(item):
    seed, path = item["seed"], item["commands"]
    env.reset(seed=seed, options=item["scene"])
    order = ["interval", "sample"]
    if seed % 2:
        order.reverse()
    return dict(seed=seed, **{k: replay(path, k == "interval") for k in order})


def one_plan(item, method, mode):
    seed, scene = item["seed"], item["scene"]
    env.reset(seed=seed, options=scene)
    nodes, queries, unknown = arc.nodes, arc.queries, arc.unknown
    meter = Budget(ms=args.ms)
    env.arm.meter = meter
    try:
        path = plan(env, method, seed, edge_check=arc.can_execute_from if mode == "interval" else None)
        meter.tick()
        status = "no_plan" if path is None else "proposed"
    except Exhausted:
        path, status = None, "timeout"
    finally:
        elapsed = meter.elapsed
        env.arm.meter = None
    row = dict(method=method, mode=mode, ms=elapsed, checks=meter.checks, path=path,
               nodes=arc.nodes-nodes, distance_queries=arc.queries-queries, unknown=arc.unknown-unknown)
    if path is not None:
        audit = verifier.replay(scene, path, step=.009, clearance=False)
        status = "verified" if audit["success"] else "rejected"
        row.update(audit=audit, arc_replay=replay(path, True)["status"])
    return dict(**row, status=status)


def planning(item):
    jobs = [(k, m) for k in ("ik8", "rrt", "detour") for m in ("interval", "sample")]
    np.random.default_rng(item["seed"]).shuffle(jobs)
    return dict(seed=item["seed"], results=[one_plan(item, *job) for job in jobs])


def scan(item):
    scene, seed = item["scene"], item["seed"]
    env.reset(seed=seed, options=scene)
    verifier.scene.place(scene["angles"], scene["goal"], scene["obstacles"])
    ref = verifier.scene.arm
    q = env.arm.data.qpos
    checks = gaps = misses = false_blocks = nodes = queries = 0
    elapsed = 0.
    partitions = {}
    for j in range(7):
        n0, p0 = arc.nodes, arc.queries
        t0 = perf_counter()
        cells = arc.intervals(q, j+1)
        elapsed += (perf_counter()-t0)*1000
        nodes += arc.nodes-n0
        queries += arc.queries-p0
        partitions[j+1] = [asdict(cell) for cell in cells]
        ref.data.qpos[:] = q
        for cell in cells:
            if cell.status == "unknown":
                gaps += cell.hi-cell.lo
                continue
            count = math.ceil((cell.hi-cell.lo)/.09)
            for angle in np.linspace(math.radians(cell.lo), math.radians(cell.hi), count+1):
                ref.data.qpos[j] = angle
                mj.mj_fwdPosition(ref.model, ref.data)
                checks += 1
                if cell.status == "free" and ref.data.ncon:
                    misses += 1
                if cell.status == "blocked" and not ref.data.ncon:
                    false_blocks += 1
    return dict(seed=seed, checks=checks, gap_deg=gaps, misses=misses, false_blocks=false_blocks,
                nodes=nodes, distance_queries=queries, ms=elapsed, partitions=partitions)


def stats(rows):
    return dict(status=dict(Counter(r["status"] for r in rows)),
                mean_ms=float(np.mean([r["ms"] for r in rows])),
                median_ms=float(np.median([r["ms"] for r in rows])),
                p95_ms=float(np.percentile([r["ms"] for r in rows], 95)),
                checks=sum(r["checks"] for r in rows),
                distance_queries=sum(r["distance_queries"] for r in rows),
                nodes=sum(r["nodes"] for r in rows))


def summarize(mode, rows):
    if mode == "history":
        return {k: dict(**stats([r[k] for r in rows]),
                        rejected={r["seed"]: r[k] for r in rows if r[k]["status"] != "free"})
                for k in ("interval", "sample")}
    if mode == "scan":
        cells = [c for r in rows for partition in r["partitions"].values() for c in partition]
        total = sum(c["hi"]-c["lo"] for c in cells)
        return dict(axes=len(rows)*7, total_deg=total, cells=dict(Counter(c["status"] for c in cells)),
                    mean_axis_ms=sum(r["ms"] for r in rows)/(len(rows)*7),
                    **{k: sum(r[k] for r in rows) for k in
                       ("checks", "misses", "false_blocks", "gap_deg", "nodes", "distance_queries")})
    summary = {}
    for method in ("ik8", "rrt", "detour"):
        summary[method] = {}
        for m in ("interval", "sample"):
            data = [r for row in rows for r in row["results"]
                    if r["method"] == method and r["mode"] == m]
            summary[method][m] = dict(**stats(data), unknown_edges=sum(r["unknown"] for r in data),
                                      arc_replay=dict(Counter(r["arc_replay"] for r in data if r["path"] is not None)))
    return summary


def inspect(seed, command):
    item = next((r for r in records(DEV) if r["seed"] == seed), None)
    if item is None or not 1 <= command <= len(item["commands"]):
        raise ValueError("Expected a Phase 11 seed and a valid 1-based command index")
    env.reset(seed=seed, options=item["scene"])
    q = env.arm.data.qpos.copy()
    for j, t in item["commands"][:command-1]:
        q[j-1] = math.radians(t)
    joint, target = item["commands"][command-1]
    cells = arc.intervals(q, joint)
    start = math.degrees(q[joint-1])
    component = reachable(cells, start)
    return dict(seed=seed, command=command, joint=joint, start=start, target=target,
                edge=asdict(arc.check(q, joint, target)), intervals=[asdict(x) for x in cells],
                reachable=asdict(component) if component else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=("inspect", "history", "scan", "planning"), default="inspect")
    p.add_argument("--seed", type=int, default=11000170)
    p.add_argument("--command", type=int, default=6)
    p.add_argument("--resolution", type=float, default=.005)
    p.add_argument("--margin-mm", type=float, default=0.)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--output", type=Path)
    p.add_argument("--svg", type=Path, help="Plot one inspected command")
    args = p.parse_args()
    if not (math.isfinite(args.ms) and args.ms > 0 and args.workers >= 1):
        p.error("Expected positive time and worker count")
    if args.mode == "scan" and args.margin_mm != 0:
        p.error("Reference contacts compare zero-margin classifications only")
    init(args)
    if args.mode == "inspect":
        case = inspect(args.seed, args.command)
        if args.svg:
            from .plot13 import diagram
            args.svg.write_text(diagram(case), encoding="utf8")
        print(json.dumps(case, indent=2))
        return
    if args.svg:
        p.error("--svg is only available in inspect mode")
    if not args.output:
        p.error("Select a new --output directory")
    args.output.mkdir(parents=True, exist_ok=False)
    fn = dict(history=history, scan=scan, planning=planning)[args.mode]
    sources = {"dev": DEV} if args.mode == "history" else {g: DATA/(g+".jsonl") for g in GROUPS}
    report = {}
    with ProcessPoolExecutor(args.workers, initializer=init, initargs=(args,)) as pool:
        for group, source in sources.items():
            rows = list(pool.map(fn, records(source)))
            freeze(args.output/(group+".jsonl"), rows)
            report[group] = dict(count=len(rows), sha256=fingerprint(source),
                                 results=summarize(args.mode, rows))
            print(group, len(rows), flush=True)
    write_json(args.output/"metrics.json", dict(config=dict(vars(args), output=str(args.output),
              mujoco=mj.__version__, numpy=np.__version__), report=report))


if __name__ == "__main__":
    main()
