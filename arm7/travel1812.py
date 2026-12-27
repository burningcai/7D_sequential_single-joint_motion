"""Check the rotation cost of shortening a four-command path to three."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import inf
from pathlib import Path

import numpy as np

from .audit1812 import CrossCheck, load
from .phase1812 import DATA, WORKERS, NativeArc, freeze, placed, tasks, verify_path
from .triples1812 import Geometry, Orders, TOLERANCE, candidates, inspect_cells


def floor(start, axes, box):
    """Total variation dominates net displacement, including repeated commands."""
    return float(sum(max(lo-start[j], start[j]-hi, 0.) for j, (lo, hi) in zip(axes, box)))


def compare(pair):
    row, task = pair
    _, item, _, old, _ = task
    arm = placed(item["robot"], item["scene"])
    audit = CrossCheck(arm)
    geo = Geometry(arm, audit)
    arc = NativeArc(arm)
    # Include the A,B,A families whenever a two-axis endpoint is possible.
    if row["search"]["stages"]["1"]["roots"]:
        raise ValueError("Expected only pairs and triples to survive")
    pairs, _, _ = geo.cover(list(combinations(range(len(geo.start)), 2)), radius=.003)
    cells, _, _ = geo.cover(list(combinations(range(len(geo.start)), 3)))
    lower = inf
    best = row["witness"]
    initial = upper = best["audit"]["rotation_deg"]
    old_cost = old["audit"]["rotation_deg"]
    checks = cuts = refined = 0
    for ids, box in pairs:
        for j in ids:
            domain = box+(tuple(geo.limits[j].tolist()),)
            path, stats = inspect_cells(arc, geo, [(ids, domain)], max_cells=3000, width=.002, repeat=j)
            if path is not None or stats["unresolved"]:
                lower = min(lower, floor(geo.start, ids, box))
            if path is not None:
                candidate = verify_path(item, arm, path)
                if candidate["audit"]["rotation_deg"] < upper:
                    best, upper = candidate, candidate["audit"]["rotation_deg"]
    queue = sorted((floor(geo.start, ids, box), ids, box) for ids, box in cells)
    if queue:
        probes, errors = candidates(geo, np.array([v[1] for v in queue]), np.array([v[2] for v in queue]))
        orders = {}
        for (lb, ids, box), probe, error in zip(queue, probes, errors, strict=True):
            if lb > upper+1e-7:
                lower = min(lower, lb)
                break
            if ids not in orders:
                orders[ids] = Orders(arc, ids)
            q = tuple(probe.tolist()) if error <= TOLERANCE else tuple((a+b)*.5 for a, b in box)
            checks += 1
            status, path = orders[ids].probe(q, box)
            if status in ("blocked", "contact"):
                audit.collision(ids, None, q, box, status)
                cuts += 1
                continue
            if status != "free" or error > TOLERANCE:
                path = None
                if lb < upper-2. or lb <= old_cost+1e-6:
                    refined += 1
                    path, stats = inspect_cells(arc, geo, [(ids, box)], max_cells=3000, width=.002)
                    if path is None and not stats["unresolved"]:
                        cuts += 1
                        continue
            # Every unproved cell contributes even if its probe misses the goal.
            lower = min(lower, lb)
            if path is not None:
                cost = sum(abs(t-geo.start[j-1]) for j, t in path)
                if cost < upper-1e-7:
                    best = verify_path(item, arm, path)
                    upper = best["audit"]["rotation_deg"]
    if not 0 <= lower <= upper+1e-7 or len(best["path"]) != 3:
        raise AssertionError("Invalid three-command bound")
    return dict(seed=item["seed"], previous_deg=old_cost, initial_deg=initial,
                lower_deg=lower, upper_deg=upper, improved=upper < initial-1e-7,
                necessarily_longer=lower > old_cost+1e-6, checked=checks, excluded=cuts,
                refined=refined, best=best, audit=audit.counts)


def run(folder, output):
    pairs = [(row, task) for row, task in zip(load(folder), tasks(), strict=True)
             if row["previous"] == 4 and row["upper"] == row["lower"] == 3]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = list(pool.map(compare, pairs))
    freeze(output, results)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.input, args.output)
