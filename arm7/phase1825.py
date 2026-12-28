"""Matched native 1--4 command benchmark. Never edit or reuse a run directory."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path
import tracemalloc

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .cover1825 import METHODS, search
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .orders1825 import words
from .phase1821 import verify
from .sets175 import DATA, ROBOTS, generate, placed

ROOT = Path("examples/phase1825")
BASE, N, REPEATS, WORKERS = 38_000_000, 24, 3, 4
BUDGET_MS = 200
PLAN = Path("docs/phase1825/protocol.md")


def settings():
    paths = [PLAN, DATA/"dev.jsonl", *(Path("arm7")/(m+".py") for m in
              ("finite1824", "orders1825", "cover1825", "phase1825"))]
    return dict(lock1821=verify(), inputs={p.as_posix(): fingerprint(p) for p in paths},
                base=BASE, per_robot=N, repeats=REPEATS, workers=WORKERS,
                methods=list(METHODS), snapshot_ms=BUDGET_MS)


def order(seed, r):
    # Every solver occupies each slot equally often within a robot and round.
    shift = (seed+r) % len(METHODS)
    result = METHODS[shift:]+METHODS[:shift]
    return result[::-1] if r == 1 else result


def signature(result):
    return (result["lower"], result["upper"],
            [(s["status"], s["parts"]) for s in result["stages"]])


def trial(item):
    arm = placed(item["robot"], item["scene"])
    reference = None
    runs = []
    for r in range(REPEATS):
        trial = {}
        for name in order(item["seed"], r):
            words.cache_clear()
            result = search(arm, name)
            if reference is None:
                reference = signature(result)
            if signature(result) != reference:
                raise AssertionError((item["seed"], name, "Different search outcomes or work"))
            trial[name] = result
        runs.append(trial)
    # Replay every distinct witness outside the planning timer.
    paths = {result["path"] for run in runs for result in run.values() if result["path"]}
    audits = []
    if paths:
        model = native_model(item["robot"], item["scene"])
        arc = NativeArc(arm)
        for path in sorted(paths):
            checked = check_path(arc, path)
            if checked["status"] != "free":
                raise AssertionError("Witness failed arc check")
            audit = replay(model, item["scene"], dict(path=path, target=checked["endpoint"]))
            if audit["status"] != "pass":
                raise AssertionError("Witness failed dense replay")
            audits.append(dict(path=path, **audit))
    return dict(seed=item["seed"], robot=item["robot"], runs=runs, audits=audits)


def memory(item):
    arm = placed(item["robot"], item["scene"])
    peaks = {}
    for method in METHODS:
        words.cache_clear()
        tracemalloc.start()
        try:
            search(arm, method)
            peaks[method] = tracemalloc.get_traced_memory()[1]
        finally:
            tracemalloc.stop()
    return dict(seed=item["seed"], robot=item["robot"], peak_bytes=peaks)


def run(output):
    cfg = settings()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        futures = [pool.submit(generate, name, "position", N, base=BASE) for name in ROBOTS]
        scenes = [row for task in futures for row in task.result()]
        freeze(output/"scenes.jsonl", scenes)
        results = []
        for row in pool.map(trial, scenes):
            results.append(row)
            if len(results) % 6 == 0:
                print(len(results), "scenes complete", flush=True)
        freeze(output/"trials.jsonl", results)
        dev = [i for i in records(DATA/"dev.jsonl") if i["seed"] in (22000022, 22100000, 22200000)]
        freeze(output/"memory.jsonl", list(pool.map(memory, dev)))
    if settings() != cfg:
        raise AssertionError("Experiment changed during execution")
    write_json(output/"hashes.json", {n: fingerprint(output/n) for n in
                                      ("settings.json", "scenes.jsonl", "trials.jsonl", "memory.jsonl")})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
