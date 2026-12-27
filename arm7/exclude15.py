"""Independent exclusion check via uniform validity on dyadic cells, without learned cuts."""
import argparse
from math import radians
from pathlib import Path

import numpy as np

from .audit12 import records, write_json
from .baselines import Budget
from .env import ReachEnv
from .ik import IKSolver
from .intervals import ArcChecker
from .phase14 import SOURCES
from .yield14 import indices


def verify(arc, goal, min_width=.005, max_extra=None, *, first_only=False):
    """Overapproximate reachability on each cell. Any surviving leaf is inconclusive."""
    arm = arc.arm
    start = arm.degrees
    n = len(start)
    full = (1 << n)-1
    if not np.isfinite(min_width) or min_width <= 0 or (max_extra is not None
            and (not np.isfinite(max_extra) or max_extra < 0)):
        raise ValueError("Invalid diagnostic width or excess")
    if np.any(abs(start-goal) <= 1e-10):
        raise ValueError("This diagnostic assumes all joints change")
    q = [np.deg2rad([goal[k] if mask & (1 << k) else start[k] for k in range(n)])
         for mask in range(full+1)]

    def possible(pose, k, t):
        return arc.check(pose, k+1, float(t)).status not in ("blocked", "contact")

    forward, backward = {0}, {full}
    for mask in range(1, full+1):
        for k in indices(mask):
            prev = mask ^ (1 << k)
            if prev in forward and possible(q[prev], k, goal[k]):
                forward.add(mask)
                break
    if full in forward:
        return dict(excluded=False, reason="direct_possible")
    for mask in reversed(range(full)):
        for k in indices(full ^ mask):
            if mask | (1 << k) in backward and possible(q[mask], k, goal[k]):
                backward.add(mask)
                break

    def survives(j, lo, hi):
        bit = 1 << j
        mid = (lo+hi)*.5

        def blocked(pose):
            pairs = arc._prepare(pose, j+1)
            result, _ = arc._classify(lo, hi, pairs, True, False)
            return result.status == "blocked"

        def can_join(mask, anchor):
            # This common subarc must be crossed for every x in the cell.
            nearest = max(lo, min(hi, anchor))
            pose = q[mask].copy()
            pose[j] = radians(anchor)
            return possible(pose, j, nearest)

        def cannot_cross(mask, k):
            pose = q[mask].copy()
            pose[j] = radians(mid)
            hit = arc.check(pose, k+1, float(goal[k]))
            if hit.status not in ("blocked", "contact"):
                return False
            pose[k] = radians(hit.angle)
            if blocked(pose):
                return True
            # First contact may be very shallow. Try interior witnesses as well.
            # Every rejection still requires a proof over the WHOLE j-cell.
            if hi-lo < .05:
                for depth in range(1, 8):
                    count = 1 << depth
                    for i in range(1, count, 2):
                        pose[k] = radians(start[k]+(goal[k]-start[k])*i/count)
                        if blocked(pose):
                            return True
            return False

        reached = set()
        for mask in range(full+1):
            if mask & bit:
                continue
            enter = mask in forward and (not first_only or mask == 0)
            prev = [k for k in indices(mask) if mask ^ (1 << k) in reached]
            if not (enter or prev) or blocked(q[mask]):
                continue
            for k in prev:
                if cannot_cross(mask ^ (1 << k), k):
                    continue
                reached.add(mask)
                if mask | bit in backward and can_join(mask, goal[j]):
                    return True
                break
            if mask not in reached and enter and can_join(mask, start[j]):
                reached.add(mask)
        return False

    counts, widths, pending = [], [], []
    for j in range(n):
        left, right = arm.limits[j].tolist()
        if max_extra is not None:
            left = max(left, min(start[j], goal[j])-max_extra/2)
            right = min(right, max(start[j], goal[j])+max_extra/2)
        cells = [(left, right)]
        leaves = []
        while cells:
            lo, hi = cells.pop()
            if not survives(j, lo, hi):
                leaves.append(hi-lo)
            elif hi-lo <= min_width:
                pending.append((j+1, lo, hi))
                return dict(excluded=False, unresolved=pending, reason="surviving_cell")
            else:
                mid = (lo+hi)*.5
                cells.extend(((lo, mid), (mid, hi)))
        counts.append(len(leaves))
        widths.append(sum(leaves))
    return dict(excluded=not pending, leaf_counts=counts, excluded_deg=widths, unresolved=pending)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seeds", type=int, nargs="+", default=[11000173, 11000368, 12000016])
    args = p.parse_args()
    env = ReachEnv(hybrid=True, multi=True)
    arc = ArcChecker(env.scene, resolution=.00001)
    data = {r["seed"]: r for r in records(SOURCES["hard"])}
    report = {}
    for seed in args.seeds:
        env.reset(options=data[seed]["scene"])
        arm = env.arm
        arm.meter = Budget()
        goal = next(IKSolver(arm).candidates(np.random.default_rng(seed)))[1]
        result = verify(arc, goal)
        report[seed] = dict(**result, target=goal.tolist(), checks=arm.meter.checks, ms=arm.meter.elapsed)
        arm.meter = None
        print(seed, result["excluded"], result.get("leaf_counts"), len(result.get("unresolved", [])), flush=True)
    write_json(args.output, report)


if __name__ == "__main__":
    main()
