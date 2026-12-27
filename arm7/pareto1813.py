"""Offline expansion of a verified position-planning portfolio."""
from itertools import combinations

import numpy as np

from .audit1812 import CrossCheck
from .sparse1811 import SubsetIK
from .timing1813 import Profile, dominates, frontier, motion
from .triples1812 import Geometry, inspect_cells


def proposal(start, path, source, profile):
    return dict(source=source, path=path, **profile.cost(start, path))


def expand(arc, initial, seed, profile=Profile(), *, angles=None):
    """Try all supports from two IK starts. Do not prune by command count alone."""
    arm = arc.arm
    ik = SubsetIK(arm, edge_check=arc.can_execute_from)
    start = arm.degrees
    origin = start if angles is None else angles
    n = len(start)
    rng = np.random.default_rng(seed)
    guesses = (start, start+rng.normal(0., 35., n))
    queue = []
    for k in range(1, n+1):
        for mask in combinations(range(n), k):
            for guess in guesses:
                target = ik.solve_mask(mask, guess)
                if target is None:
                    continue
                # Order does not change a direct plan's cost under a uniform per-command delay.
                delta = np.deg2rad(target)-arm.data.qpos
                path = [(j+1, float(target[j])) for j in mask if abs(delta[j]) > 1e-12]
                queue.append((proposal(origin, path, "subset", profile), target))
    kept = frontier(initial)
    screened = free = 0
    for probe, target in sorted(queue, key=lambda pair: pair[0]["motion_s"]):
        if any(dominates(candidate, probe) for candidate in kept):
            continue
        screened += 1
        route = ik.order(target, budget=n)
        if route is not None:
            free += 1
            kept = frontier(kept+[proposal(origin, route, "subset", profile)])
    return kept, dict(attempts=2*(2**n-1), endpoints=len(queue), screened=screened, free=free)


def box_time(start, ids, box, limits):
    # A repeated joint's net rotation is a relaxation of its actual travel.
    return sum(motion(0., max(lo-start[j], start[j]-hi, 0.), *limits[j]).duration
               for j, (lo, hi) in zip(ids, box))


def triple_floor(arc, profile=Profile()):
    """For scenes with known minimum 3 and no single-axis endpoint. Exclude in time order."""
    audit = CrossCheck(arc.arm)
    geo = Geometry(arc.arm, audit)
    axes = range(len(geo.start))
    limits = profile.limits(len(geo.start))
    roots = []
    for k in (1, 2, 3):
        masks = list(combinations(axes, k))
        cells, visited, excluded = geo.cover(masks, radius=.009 if k == 3 else .003)
        if cells is None or 2*(excluded+len(cells)) != visited+len(masks) or (k == 1 and cells):
            raise ValueError("Incomplete coverage or possible single-axis endpoint")
        for ids, box in cells:
            bound = box_time(geo.start, ids, box, limits)
            if k == 2:
                for j in ids:
                    roots.append((bound, ids, box+(tuple(geo.limits[j].tolist()),), j))
            else:
                roots.append((bound, ids, box, None))
    for count, (lb, ids, box, repeat) in enumerate(sorted(roots)):
        path, stats = inspect_cells(arc, geo, [(ids, box)], max_cells=3000, width=.002,
                                    repeat=repeat)
        # An unresolved box must cap the lower bound even if no witness was found.
        if path is not None or stats["unresolved"]:
            return dict(lower_motion_s=float(lb), roots=len(roots), excluded=count,
                        unresolved=bool(stats["unresolved"]), audit=audit.counts), path
    raise AssertionError("All three-command paths excluded despite a verified witness")
