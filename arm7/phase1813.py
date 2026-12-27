"""Compare command count, travel and execution time on Phase 18.12 development tasks."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from pathlib import Path
from time import perf_counter

from .anytime189 import CachedArc
from .audit12 import fingerprint, freeze, records, write_json
from .audit1812 import load
from .pareto1813 import expand, proposal, triple_floor
from .phase175 import NativeArc, native_model, placed, validate
from .phase1812 import DATA as PRIOR, WORKERS, tasks
from .timing1813 import Profile, envelope

DATA = Path("examples/phase1813")
DEFAULT = Profile()


def jobs():
    costs = {r["seed"]: r for r in records(PRIOR/"travel.jsonl")}
    for row, (group, item, _, old, _) in zip(load(PRIOR), tasks(), strict=True):
        seed = item["seed"]
        if (seed != row["seed"] or group != row["group"] or row["robot"] != item["robot"]
                or (seed in costs) != (row["previous"] == 4 and row["upper"] == row["lower"] == 3)):
            raise ValueError("Mismatched development records")
        routes = {}
        for name, event in (("previous", old), ("witness", row["witness"]),
                            ("travel", costs.get(seed, {}).get("best"))):
            if event:
                if event["status"] != "verified":
                    raise ValueError("Unverified input")
                routes[name] = event["path"]
        yield group, item, row["lower"], routes


def solve(job, profile=DEFAULT):
    group, item, lower, routes = job
    seed, name, layout = item["seed"], item["robot"], item["scene"]
    arm = placed(name, layout)
    arc = CachedArc(arm)
    start = layout["angles"]
    initial = [proposal(start, path, source, profile) for source, path in routes.items()]
    bound = None
    before = perf_counter()
    if "travel" in routes:
        bound, path = triple_floor(arc, profile)
        if path is not None:
            initial.append(proposal(start, path, "interval", profile))
    then = perf_counter()
    kept, stats = expand(arc, initial, seed, profile, angles=start)
    end = perf_counter()
    # Independent sweep and dense replay for all reported candidates, including references.
    checker, model = NativeArc(arm), native_model(name, layout)
    checked = {}
    for plan in initial+kept:
        key = tuple(map(tuple, plan["path"]))
        if key not in checked:
            target = list(start)
            for j, angle in key:
                target[j-1] = angle
            result = validate(item, plan["source"], checker, model, dict(target=target), key)
            if tuple(result["path"]) != key or len(key) < lower:
                raise ValueError("Noncanonical path or inconsistent command lower bound")
            checked[key] = result["audit"]["error_mm"]
        plan.update(profile.cost(start, key), error_mm=checked[key])
        if bound and len(key) == 3 and plan["motion_s"]+1e-8 < bound["lower_motion_s"]:
            raise ValueError("Invalid time bound")
    return dict(seed=seed, group=group, robot=name, lower=lower, start=start,
                initial=initial,
                bound=bound, frontier=kept, envelope=envelope(kept), verified=len(checked),
                search=stats, expand_ms=1000*(end-then), bound_ms=1000*(then-before))


def signature():
    return dict(profile=asdict(DEFAULT), workers=WORKERS,
                inputs={f: fingerprint(PRIOR/f) for f in ("config.json", "travel.jsonl")},
                code={f: fingerprint(Path("arm7")/(f+".py")) for f in (
                    "timing1813", "pareto1813", "phase1813", "audit1812", "ik", "anytime189",
                    "controller", "compare13", "sets175", "audit175")})


def run(output):
    cfg = signature()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for r in pool.map(solve, jobs()):
            rows.append(r)
            if len(rows) % 32 == 0:
                print(len(rows), "scenes,", sum(v["verified"] for v in rows), "paths", flush=True)
    if signature() != cfg:
        raise ValueError("Solver or input changed during benchmark")
    freeze(output/"episodes.jsonl", rows)
    write_json(output/"config.json", {f: fingerprint(output/f) for f in ("settings.json", "episodes.jsonl")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.output:
        run(args.output)
    else:
        job = next((job for job in jobs() if job[1]["seed"] == args.seed), None)
        if job is None:
            p.error("Unknown development seed")
        print(json.dumps(solve(job), allow_nan=False, indent=2))
