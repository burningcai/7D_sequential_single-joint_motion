"""Scaling and checks for Phase 18.26. Do not time a traced allocation run."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import gc
from pathlib import Path
from statistics import median
from time import perf_counter
import tracemalloc

from .audit12 import records, write_json
from .audit1825 import cross, extend
from .finite1824 import Status, groups, route
from .phase1824 import layer_size
from .phase1826 import CAP, ROOT, inputs, solve, placed, verify_path


def peak(fn):
    gc.collect()
    tracemalloc.start()
    try:
        result = fn()
        return result, tracemalloc.get_traced_memory()[1]
    finally:
        tracemalloc.stop()


def graph(n, k):
    calls = 0

    def edge(r, j):
        nonlocal calls
        calls += 1
        return Status.VERIFIED

    for counts in groups(n, k):
        verdict, word = route(counts, edge)
        if verdict != Status.VERIFIED or len(word) != k:
            raise ValueError("Unexpected graph result")
    return calls


def discrete(n, k):
    counts = layer_size(n, k)["total"]
    times = []
    for _ in range(3):
        t = perf_counter()
        calls = graph(n, k)
        times.append(1000*(perf_counter()-t))
    traced, memory = peak(lambda: graph(n, k))
    if not traced == calls <= counts["edges"]:
        raise ValueError("Inconsistent query count")
    return dict(n=n, k=k, **counts, calls=calls, times_ms=times,
                median_ms=median(times), peak_bytes=memory)


def profile(item):
    arm = placed(item["robot"], item["scene"])
    stages = []
    for k in range(1, 5):
        r, memory = peak(lambda: solve(arm, horizon=k, cap=CAP))
        if len(r["stages"]) != k:
            raise ValueError("Unexpected early solution")
        stages.append(dict(k=k, peak_bytes=memory, lower=r["lower"], upper=r["upper"]))
    return dict(robot=item["robot"], seed=item["seed"], stages=stages)


def confirm(task):
    item, _, path = task
    ref = cross(item)
    if ref["lower"] != 4 or ref["upper"] is not None:
        raise ValueError("Lower layers not closed by reference method")
    # The 18.25 traversal uses different split priorities and no shared
    # Orders object between cells. The geometric tests remain common.
    fourth = extend(item, cap=CAP)
    if "path" in fourth or any(p.get("stopped") or p["open"] for p in fourth["parts"].values()):
        raise ValueError("Fourth layer not closed by reference method")
    return dict(seed=item["seed"], reference=ref, fourth=fourth,
                witness=verify_path(item, placed(item["robot"], item["scene"]), path))


def run(root):
    rows = records(root/"cases.jsonl")
    tasks = {task[0]["seed"]: task for task in inputs()}
    samples = {}
    for r in rows:
        if r["cohort"] == "cohort72" and len(r["search"]["stages"]) == 4:
            samples.setdefault(r["robot"], tasks[r["seed"]][0])
    with ProcessPoolExecutor(max_workers=4) as pool:
        confirm_jobs = [pool.submit(confirm, tasks[r["seed"]]) for r in rows if r["lower"] == 5]
        mem = list(pool.map(profile, samples.values()))
        checks = [job.result() for job in confirm_jobs]
    print("Reference checks:", [r["seed"] for r in checks], flush=True)
    return dict(checks=checks, native=mem,
                graph=[discrete(n, k) for n in (6, 7) for k in range(1, 9)])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("Use a new file")
    write_json(args.output, run(args.input))
