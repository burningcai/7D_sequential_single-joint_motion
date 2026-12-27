"""Supplement inconclusive fixed-order / fixed-allocation searches with deeper contact probes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .allpairs188 import Family, allocation
from .audit12 import fingerprint, freeze, write_json
from .baselines import Budget, Exhausted
from .boxes187 import at, crossing, obstructed
from .phase1818 import (CELLS, EPSILON, LIMIT, WORKERS, NativeArc, checked, inputs,
                        native_model, placed)
from .report1818 import load

WIDTH = .000025


class DeepFamily(Family):
    """Seek extra contact witnesses for narrow surviving cells, never certify by sampling."""

    def edge(self, pose, j, dest, point, box):
        uncertain = super().edge(pose, j, dest, point, box)
        if not uncertain or max(box[i][1]-box[i][0] for i in uncertain) > .05:
            return uncertain
        q = tuple(at(s, point) for s in pose)
        t = at(dest, point)
        if self.cache[q, j, t].status not in ("contact", "blocked"):
            return uncertain
        for divisions in (64, 128):
            for k in range(1, divisions, 2):
                witness = list(q)
                x = q[j]+(t-q[j])*k/divisions
                witness[j], sweep = crossing(pose[j], dest, x, point, box)
                ranges = [(h, box[s]) for h, s in enumerate(pose) if h != j and isinstance(s, int)]
                if sweep[0] < sweep[1]:
                    ranges.append((j, sweep))
                if obstructed(self.arc, witness, ranges):
                    self.stats["blocked"] += 1
                    self.stats["deep_rejections"] += 1
                    self.stats["two_dimensional"] += int(len(ranges) == 2)
                    return None
        return uncertain


def solve(arm, goal, incumbent, fixed):
    path = incumbent["path"]
    group = DeepFamily(NativeArc(arm), goal, allocation(path), path, {}, {})
    if fixed:
        group.order = tuple(j for j, _ in path)
    group.push(group.restrict(group.upper), set(), set(), group.upper-EPSILON)
    meter = arm.meter = Budget(ms=LIMIT)
    stop = "unresolved"
    try:
        while group.queue and group.upper-group.lower > EPSILON+1e-10:
            if group.queue[0][0] >= group.upper-EPSILON:
                break
            if group.stats["cells"] >= CELLS:
                stop = "cells"
                break
            group.step(group.upper, EPSILON, WIDTH)
    except Exhausted as exc:
        stop = str(exc)
    finally:
        arm.meter = None
    lo, hi = max(group.lower, incumbent["lower_deg"]), group.upper
    if lo > hi+1e-8:
        raise ValueError("Conflicting bounds for the same search domain")
    return dict(path=group.best, stop="bounded" if hi-lo <= EPSILON+1e-10 else stop,
                lower_deg=lo, upper_deg=hi, gap_deg=hi-lo, ms=meter.elapsed, checks=meter.checks,
                **group.stats)


def trial(task):
    item, row = task
    goal = item["fixed_target"]
    arm = placed(item["robot"], item["scene"], goal)
    model = native_model(item["robot"], item["scene"])
    stages = {}
    for key in ("fixed", "reorder"):
        prior = row["stages"][key]
        if prior["stop"] != "bounded":
            info = solve(arm, goal, prior, key == "fixed")
            witness = checked(item, arm, model, info.pop("path"), key)
            stages[key] = {**info, **witness}
    return dict(seed=item["seed"], stages=stages)


def settings(folder):
    return dict(source=fingerprint(folder/"config.json"), code=fingerprint(Path(__file__)),
                width=WIDTH, workers=WORKERS)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    rows, _, _ = load(args.input)
    todo = [(job[0], row) for job, row in zip(inputs(), rows, strict=True)
            if any(row["stages"][m]["stop"] != "bounded" for m in ("fixed", "reorder"))]
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        results = []
        for row in pool.map(trial, todo):
            results.append(row)
            print(row["seed"], [(m, s["stop"], round(s["upper_deg"], 3), round(s["gap_deg"], 3))
                                for m, s in row["stages"].items()], flush=True)
    log = args.output/"detail.jsonl"
    freeze(log, results)
    write_json(args.output/"config.json", dict(settings=settings(args.input), log=fingerprint(log)))
