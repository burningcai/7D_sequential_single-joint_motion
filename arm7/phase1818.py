"""Nested K=2 diagnostics and unseeded time curves for the Phase 18.17 development subset."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from .allpairs188 import AllPairs, allocation
from .anytime189 import CachedArc, plan
from .audit12 import fingerprint, freeze, write_json
from .audit186 import audit
from .baselines import Budget
from .boxes187 import BoxSearch
from .phase175 import validate
from .phase1817 import NativeArc, cases, native_model, placed, signature as previous_signature
from .report1817 import extra_groups, load

SOURCE = Path("examples/phase1817/logs.zip")
TIMES = (200, 500, 1000, 2000, 5000, 10000)
REPEATS = 3
WORKERS = 4
MODES = ("fixed", "reorder", "all")
EPSILON, WIDTH, CELLS, LIMIT = .5, .002, 50000, 90000


def signature():
    cfg = previous_signature()
    for name in ("audit186", "exclude15", "report1817", "phase1818"):
        cfg["code"][name] = fingerprint(Path("arm7")/(name+".py"))
    with ZipFile(SOURCE) as archive:
        source = json.loads(archive.read("config.json"))["logs"]
    return dict(source=source, inputs=cfg["inputs"], code=cfg["code"], times=list(TIMES),
                repeats=REPEATS, workers=WORKERS, epsilon=EPSILON, width=WIDTH, cells=CELLS,
                limit_ms=LIMIT)


def inputs():
    with ZipFile(SOURCE) as archive:
        runs, _ = load(archive)
    rows = runs[200]
    selected = extra_groups(rows)["2"]["scenes"]
    items = {item["seed"]: item for _, item in cases(200)}
    result = []
    for record in selected:
        seed = record["seed"]
        sources = [next(x for x in trial if x["seed"] == seed)["results"] for trial in rows]
        path = sources[0]["anytime"]["path"]
        if any(s["anytime"]["path"] != path for s in sources) or len(allocation(path)) != 2:
            raise ValueError("Expected a stable two-extra-command reference")
        result.append((items[seed], path, record["refined_deg"]))
    if len(result) != 9:
        raise ValueError("Unexpected development subset")
    return result


def checked(item, arm, model, path, method):
    target = item["fixed_target"]
    result = validate(item, method, NativeArc(arm), model, dict(target=target), path)
    if list(map(tuple, result["path"])) != list(map(tuple, path)):
        raise ValueError("Unexpected command normalization")
    return dict(path=result["path"], audit=result["audit"], axes=allocation(path))


def curve(job):
    # The clock starts inside plan(). No previous paths, bounds or labels are passed.
    item, repeat = job
    target = item["fixed_target"]
    arm = placed(item["robot"], item["scene"], target)
    raw = plan(CachedArc(arm), item["seed"]+repeat*100000000, fixed_target=target, ms=TIMES[-1])
    model = native_model(item["robot"], item["scene"])
    verified = {}
    checkpoints = {}
    for ms in TIMES:
        event = next((e for e in reversed(raw["events"]) if e["ms"] <= ms), None)
        if not event:
            checkpoints[str(ms)] = None
            continue
        path = event["path"]
        if path not in verified:
            verified[path] = checked(item, arm, model, path, "curve")
        checkpoints[str(ms)] = {**event, **verified[path]}
    # Keep the complete chronology of path changes, omitting bound-only updates.
    changes = []
    for e in raw["events"]:
        if not changes or changes[-1]["path"] != e["path"]:
            changes.append(e)
    return dict(seed=item["seed"], repeat=repeat, elapsed_ms=raw["elapsed_ms"], stop=raw["stop"],
                checks=raw["checks"], cells=raw["cells"], changes=changes, checkpoints=checkpoints)


def optimize(item, arm, model, path, mode):
    target = item["fixed_target"]
    arc = NativeArc(arm)
    if mode == "all":
        solver = AllPairs(arc, target, path)
    else:
        order = [j for j, _ in path] if mode == "fixed" else None
        solver = BoxSearch(arc, target, allocation(path), order=order, incumbent=path)
    meter = arm.meter = Budget(ms=LIMIT)
    try:
        info = solver.run(epsilon=EPSILON, width=WIDTH, max_cells=CELLS)
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    solution = checked(item, arm, model, info.pop("path"), mode)
    if not isclose(solution["audit"]["rotation_deg"], info["upper_deg"], abs_tol=1e-8):
        raise ValueError("Cost mismatch")
    return {**info, **solution, "ms": elapsed, "checks": meter.checks}


def diagnostic(job):
    item, path, refined = job
    target = item["fixed_target"]
    proof = audit(item, target, ms=30000)
    arm = placed(item["robot"], item["scene"], target)
    model = native_model(item["robot"], item["scene"])
    reference = checked(item, arm, model, path, "reference")
    stages = {}
    for mode in MODES:
        stages[mode] = optimize(item, arm, model, path, mode)
        path = stages[mode]["path"]
    return dict(seed=item["seed"], robot=item["robot"], target=target,
                reference=reference, refined_deg=refined, proof=proof, stages=stages)


def run(output):
    tasks = inputs()
    output.mkdir(parents=True, exist_ok=False)
    cfg = dict(settings=signature(), mujoco=mj.__version__, numpy=np.__version__, logs={})

    def save(name, rows):
        freeze(output/name, rows)
        cfg["logs"][name] = fingerprint(output/name)
        write_json(output/"config.json", cfg)

    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for i in range(1, REPEATS+1):
            rows = list(pool.map(curve, [(item, i) for item, _, _ in tasks]))
            save(f"r{i}.jsonl", rows)
            print("curve", i, [(r["seed"], r["stop"]) for r in rows], flush=True)
        rows = []
        for row in pool.map(diagnostic, tasks):
            rows.append(row)
            print(row["seed"], row["proof"]["excluded"],
                  [(s["stop"], round(s["upper_deg"], 2), round(s["gap_deg"], 3))
                   for s in row["stages"].values()], flush=True)
        save("episodes.jsonl", rows)
    if cfg["settings"] != signature():
        raise ValueError("Inputs changed during the run")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int, help="One selected seed, offline diagnosis only")
    args = parser.parse_args()
    if args.output:
        run(args.output)
    else:
        job = next((j for j in inputs() if j[0]["seed"] == args.seed), None)
        if job is None:
            parser.error("Expected a selected development seed")
        print(json.dumps(diagnostic(job), indent=2, allow_nan=False))
