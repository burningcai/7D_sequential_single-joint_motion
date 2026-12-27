"""Fixed-solver check on a new blocked development cohort, separate from Phase 18.5."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .phase185 import optimize
from .phase189 import (BUDGET, REPEATS, SOURCE, WORKERS, NativeArc, measure,
                       native_model, placed, solve)
from .report18 import paired, won
from .sets175 import ROBOTS, generate

BASE = 31000000
PER_ROBOT = 32
METHODS = ("multi", "rrt_opt", "anytime")
SOLVERS = ("anytime189", "phase189", "multisplit186", "allpairs188", "boxes187",
           "propagate15", "optimize185", "native_arc175", "phase185", "phase186")


def signature():
    return dict(base=BASE, per_robot=PER_ROBOT, robots=list(ROBOTS), methods=list(METHODS),
                repeats=list(REPEATS), ms=BUDGET, workers=WORKERS,
                code={m: fingerprint(Path("arm7")/(m+".py")) for m in SOLVERS})


def query(item, repeat):
    arm = placed(item["robot"], item["scene"], item["fixed_target"])
    independent = native_model(item["robot"], item["scene"])
    order = list(METHODS)
    np.random.default_rng(item["seed"]+repeat*100000000).shuffle(order)
    results = {}
    for m in order:
        if m == "multi":
            result = solve(item, NativeArc(arm), independent, BUDGET)
        elif m == "rrt_opt":
            _, result = optimize(item, NativeArc(arm), independent, BUDGET)
        else:
            result = measure(item, arm, independent, m, (BUDGET,))
        if result["target"] != item["fixed_target"]:
            raise ValueError("Target changed")
        results[m] = result
    return dict(seed=item["seed"], robot=item["robot"], results=results)


def read(folder):
    meta = json.loads((folder/"config.json").read_text(encoding="utf8"))
    if meta["settings"] != signature():
        raise ValueError("Experiment signature changed")
    for name, digest in meta["logs"].items():
        if fingerprint(folder/name) != digest:
            raise ValueError("Changed experiment file")
    items = records(folder/"scenes.jsonl")
    seeds = {r["seed"] for r in items}
    if (len(seeds) != len(items) or seeds.intersection(r["seed"] for r in records(SOURCE))
            or len(items) != PER_ROBOT*len(ROBOTS)):
        raise ValueError("Invalid development cohort")
    for i, name in enumerate(ROBOTS):
        lower = BASE+100000*i+50000
        subset = [r for r in items if r["robot"] == name]
        if len(subset) != PER_ROBOT or any(r["group"] != "blocked" or not lower <= r["seed"] < lower+50000
                                           for r in subset):
            raise ValueError("Invalid generator range")
    runs = [records(folder/f"r{i}.jsonl") for i in REPEATS]
    for rows in runs:
        for item, row in zip(items, rows, strict=True):
            if (row["seed"] != item["seed"] or row["robot"] != item["robot"]
                    or set(row["results"]) != set(METHODS)):
                raise ValueError("Unpaired log")
            for m, v in row["results"].items():
                if v["method"] != m or v["target"] != item["fixed_target"] or won(v) != ("path" in v):
                    raise ValueError("Invalid endpoint or method")
                if won(v) and (not 0 <= v["first_ms"] <= BUDGET or v["audit"]["status"] != "pass"
                               or not 0 <= v["audit"]["error_mm"] <= 1.
                               or len(v["path"]) != v["audit"]["commands"]):
                    raise ValueError("Invalid solution")
    return runs


def analyze(runs):
    rng = np.random.default_rng(1891)
    methods = {}
    for m in METHODS:
        first = [r["results"][m]["first_ms"] for rows in runs for r in rows if won(r["results"][m])]
        counts = [sum(won(r["results"][m]) for r in rows) for rows in runs]
        robots = {name: [sum(won(r["results"][m]) for r in rows if r["robot"] == name)
                         for rows in runs] for name in ROBOTS}
        methods[m] = dict(verified=counts, robots=robots, p95_first_ms=float(np.percentile(first, 95)),
                          mean_ms=float(np.mean([r["results"][m]["ms"] for rows in runs for r in rows])))
    return dict(n=len(runs[0]), methods=methods,
                comparisons={m: paired(runs, m, "anytime", rng) for m in METHODS[:-1]})


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    setup = signature()
    write_json(folder/"settings.json", setup)
    files = ["settings.json", "scenes.jsonl"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks = [pool.submit(generate, name, "blocked", PER_ROBOT, base=BASE) for name in ROBOTS]
        items = [r for task in tasks for r in task.result()]
        freeze(folder/"scenes.jsonl", items)
        print("Generated", len(items), flush=True)
        for repeat in REPEATS:
            rows = list(pool.map(partial(query, repeat=repeat), items))
            files.append(f"r{repeat}.jsonl")
            freeze(folder/files[-1], rows)
            print(repeat, {m: sum(won(r["results"][m]) for r in rows) for m in METHODS}, flush=True)
    write_json(folder/"config.json", dict(settings=setup, logs={k: fingerprint(folder/k) for k in files}))
    write_json(folder/"summary.json", analyze(read(folder)))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    run(p.parse_args().output)
