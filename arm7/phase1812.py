"""Offline search audit of Phase 18.11 position tasks. No sealed inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import mujoco
import numpy as np

from .audit12 import freeze, fingerprint, write_json
from .phase1810 import WORKERS, NativeArc, native_model, placed, validate
from .report1811 import DATA as PRIOR, read, won
from .triples1812 import search

DATA = Path("examples/phase1812")
BUDGET = dict(max_cells=3000, max_boxes=300000, width=.002)


def tasks():
    with ZipFile(PRIOR/"logs.zip") as z:
        items, runs, _ = read(z)
    for group, scenes in items.items():
        for item, *rows in zip(scenes, *runs[group], strict=True):
            hits = [(i, row["results"]["sparse"]) for i, row in enumerate(rows, 1)
                    if won(row["results"]["sparse"])]
            best = min(hits, key=lambda p: (len(p[1]["path"]), p[1]["audit"]["rotation_deg"]),
                       default=(None, None))
            yield group, item, best[0], best[1], rows[0]["lower"]


def verify_path(item, arm, path):
    q = arm.degrees.copy()
    for j, angle in path:
        q[j-1] = angle
    return validate(item, "triples", NativeArc(arm), native_model(item["robot"], item["scene"]),
                    dict(target=q.tolist()), path)


def solve(task, *, budget=BUDGET, auditing=False):
    group, item, rep, prior, previous_lb = task
    arm = placed(item["robot"], item["scene"])
    arc = NativeArc(arm)
    audit = None
    if auditing:
        from .audit1812 import CrossCheck
        audit = CrossCheck(arm)
    start = perf_counter()
    result = search(arc, audit=audit, **budget)
    elapsed = (perf_counter()-start)*1000
    path = result.pop("path")
    old = len(prior["path"]) if prior else None
    new = verify_path(item, arm, path) if path is not None else None
    if new and len(new["path"]) > 3:
        raise ValueError("Unexpected witness length")
    if prior and (auditing or old == 4):
        verify_path(item, arm, prior["path"])
    upper = min([len(r["path"]) for r in (prior, new) if r] or [None])
    lower = max(previous_lb, result["lower"])
    if upper is not None and lower > upper:
        raise ValueError(f"Excluded a known solution in {item['seed']}")
    row = dict(seed=item["seed"], group=group, robot=item["robot"], repeat=rep,
               previous=old, previous_lower=previous_lb, lower=lower, upper=upper,
               tight=lower == upper, witness=new, search=result, ms=elapsed)
    if auditing:
        row["audit"] = audit.counts
    return row


def signature():
    return dict(prior=sha256((PRIOR/"logs.zip").read_bytes()).hexdigest(), workers=WORKERS, budget=BUDGET,
                numpy=np.__version__, mujoco=mujoco.__version__,
                code={name: fingerprint(Path("arm7")/(name+".py"))
                      for name in ("phase1812", "triples1812", "boxes187", "native_arc175",
                                   "intervals", "sparse1811", "phase175", "native17")})


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = signature()
    write_json(output/"settings.json", cfg)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        jobs = list(tasks())
        rows = []
        for r in pool.map(solve, jobs):
            rows.append(r)
            if len(rows) % 64 == 0:
                group = [v for v in rows if v["previous"] == 4]
                print(len(rows), len(group), "four-command cases,", sum(v["tight"] for v in group),
                      "resolved", flush=True)
    if cfg != signature():
        raise ValueError("Solver changed while running")
    freeze(output/"episodes.jsonl", rows)
    write_json(output/"config.json", {name: fingerprint(output/name)
                                      for name in ("episodes.jsonl", "settings.json")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    args = p.parse_args()
    if args.output:
        run(args.output)
    else:
        task = next((t for t in tasks() if t[1]["seed"] == args.seed), None)
        if task is None:
            p.error("Unknown development seed")
        print(json.dumps(solve(task), indent=2, allow_nan=False))
