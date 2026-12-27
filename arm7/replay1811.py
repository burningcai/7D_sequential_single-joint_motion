"""Recheck the small-support exclusions backwards and replay archived paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from math import pi, sin
from zipfile import ZipFile

import numpy as np

from .phase1811 import DATA, METHODS, REPEATS, WORKERS, placed
from .replay1810 import audit_scene
from .replay189 import play
from .report1811 import read, won
from .sparse1811 import PAD, TOLERANCE


def reverse_check(arm, masks):
    """Rotate the goal about i and compare with the TCP circle of j.

    Independent uniform grids and chord allowances instead of the planner's
    adaptive subdivision of j. A non-exclusion does not imply reachability.
    """
    axes, anchors = arm.data.xaxis, arm.data.xanchor
    start, goal = arm.tcp, arm.goal
    if np.linalg.norm(start-goal) <= TOLERANCE:
        raise ValueError("Expected a nontrivial position task")
    skipped = {tuple(j-1 for j in mask) for mask in masks}
    count = 0
    for j, axis in enumerate(axes):
        if (j,) in skipped:
            continue
        p, g = start-anchors[j], goal-anchors[j]
        h = (p-g) @ axis
        dr = np.linalg.norm(np.cross(axis, p))-np.linalg.norm(np.cross(axis, g))
        if np.hypot(h, dr) <= TOLERANCE+PAD:
            raise ValueError("Single-axis exclusion not confirmed")
        count += 1
    for i, j in combinations(range(len(axes)), 2):
        if (i, j) in skipped:
            continue
        v = goal-anchors[i]
        tangent = np.cross(axes[i], v)
        radial = np.cross(tangent, axes[i])
        center = goal-radial
        radius = np.linalg.norm(tangent)
        tcp_radius = np.linalg.norm(np.cross(axes[j], start-anchors[j]))
        for exponent in range(5, 18):
            n = 2**exponent
            t = np.arange(n)*(2*pi/n)
            orbit = center+np.cos(t[:, None])*radial+np.sin(t[:, None])*tangent
            height = ((orbit-start)*axes[j]).sum(axis=1)
            rho = np.linalg.norm(np.cross(axes[j], orbit-anchors[j]), axis=1)
            clearance = np.hypot(height, rho-tcp_radius).min()-2*radius*sin(pi/(2*n))
            if clearance > TOLERANCE+PAD:
                break
        else:
            raise ValueError(f"Could not confirm exclusion for joints {i+1}, {j+1}")
        count += 1
    return count


def audit(args):
    scene, rows = args
    arm = placed(scene["robot"], scene["scene"])
    exclusions = reverse_check(arm, rows[0]["possible_small_masks"])
    return exclusions, audit_scene(args)


def audit_all():
    with ZipFile(DATA/"logs.zip") as z:
        scenes, trials, _ = read(z)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for group, items in scenes.items():
            tasks = zip(items, zip(*trials[group], strict=True), strict=True)
            checks, paths = zip(*pool.map(audit, tasks))
            print(group, sum(checks), "exclusions confirmed,", sum(paths), "paths verified", flush=True)


def select(seed, method="sparse", repeat=1, at="best"):
    if repeat not in REPEATS or at not in ("first", "best"):
        raise ValueError("Invalid repetition or event")
    with ZipFile(DATA/"logs.zip") as z:
        scenes, trials, _ = read(z)
    for group, items in scenes.items():
        for item, row in zip(items, trials[group][repeat-1], strict=True):
            if seed != item["seed"]:
                continue
            r = row["results"].get(method)
            if r is None or not won(r):
                raise ValueError("No verified path")
            e = r["first"] if at == "first" else r
            event = dict(method=method, repeat=repeat, at=at, target=e["target"],
                         ms=r["first_ms"] if at == "first" else r["best_ms"],
                         extra=e["extra"], stage=e["stage"], lower=row["lower"],
                         path=e["path"], audit=e["audit"])
            return item, e["target"], event
    raise ValueError("Unknown scene")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--audit", action="store_true")
    p.add_argument("--method", choices=METHODS, default="sparse")
    p.add_argument("--repeat", type=int, choices=REPEATS, default=1)
    p.add_argument("--at", choices=("first", "best"), default="best")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit_all()
    else:
        try:
            case = select(args.seed, args.method, args.repeat, args.at)
        except ValueError as exc:
            p.error(str(exc))
        play(*case, view=args.view)
