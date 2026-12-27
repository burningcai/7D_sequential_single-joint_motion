"""Freeze development cohorts. The publication test set stays unseen and ungenerated."""
import argparse
from pathlib import Path
import numpy as np

from .audit12 import DEV, fingerprint, freeze, records, write_json
from .env import HOME
from .scene import Scene, make_arm


def generate(seed, count):
    scene = Scene(make_arm())
    scene.level = 4
    for s in range(seed, seed+count):
        scene.sample(np.random.default_rng(s), HOME)
        yield dict(seed=s, scene=dict(angles=scene.initial, goal=scene.arm.goal.tolist(),
                                      obstacles=scene.objects))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=13000000)
    p.add_argument("--count", type=int, default=64)
    p.add_argument("--sweep", type=Path, required=True)
    args = p.parse_args()
    dev = records(DEV)
    sweep = {r["seed"]: r for r in records(args.sweep/"episodes.jsonl")}
    if set(sweep) != {r["seed"] for r in dev}:
        p.error("Restart sweep must cover the entire development cohort")
    hard = []
    for r in dev:
        result = sweep[r["seed"]]
        if r["multi8"] != bool(result["win"] and result["win"] <= 8):
            p.error("Inconsistent legacy replay")
        if not r["multi8"]:
            kind = "order" if result["first"] and result["first"] <= 8 else "endpoint"
            hard.append(dict(seed=r["seed"], scene=r["scene"], reason=kind))
    standard = list(generate(args.seed, args.count))
    if set(sweep).intersection(r["seed"] for r in standard):
        p.error("Overlapping cohorts")
    info = {}
    for name, rows in (("standard", standard), ("hard", hard)):
        path = args.output/(name+".jsonl")
        freeze(path, rows)
        info[name] = dict(count=len(rows), sha256=fingerprint(path))
    write_json(args.output/"manifest.json", dict(dev=fingerprint(DEV), standard_seed=args.seed, **info))


if __name__ == "__main__":
    main()
