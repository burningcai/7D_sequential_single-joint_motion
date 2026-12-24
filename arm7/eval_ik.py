"""Pair all Phase 11 methods on identical new layouts and replay each success."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np
import torch

from .eval_multi import paired_change
from .ik import TOLERANCE
from .phase11 import Experiment, MODES, ROOT
from .scene import Scene, make_arm
from .train import save


def initialize(modes, policy, control, blind):
    global runner, replay
    torch.set_num_threads(1)
    runner = Experiment(modes, policy, control, blind)
    replay = Scene(make_arm())
    layout = runner.layout(0)
    for mode in modes:
        runner.run(mode, 0, layout)


def verify(scene, layout, row):
    scene.place(layout["angles"], layout["goal"], layout["obstacles"])
    if len(row["commands"]) != row["steps"] or row["steps"] > 32:
        raise ValueError("Invalid command count")
    scene.arm.execute(row["commands"])
    distance = np.linalg.norm(scene.arm.tcp-scene.arm.goal)
    if distance > TOLERANCE or abs(distance*1000-row["distance_mm"]) > 1e-6:
        raise ValueError(f"Failed independent replay on seed {row['seed']}")


def run(job):
    seed, modes = job
    scene = runner.layout(seed)
    rows = {}
    for mode in modes:
        row = runner.run(mode, seed, scene)
        if row["success"]:
            verify(replay, scene, row)
        rows[mode] = row
    return dict(seed=seed, scene=scene, results=rows)


def summarize(rows):
    wins = [r for r in rows if r["success"]]
    def avg(data, key):
        return float(np.mean([r[key] for r in data])) if data else None
    return dict(successes=len(wins), verified=len(wins), success_rate=len(wins)/len(rows),
                within_40mm=sum(r["within_40mm"] for r in rows),
                collisions=sum(r["collision"] for r in rows),
                stages=dict(Counter(r["stage"] for r in rows)),
                success_stages=dict(Counter(r["stage"] for r in wins)),
                mean_wall_ms=avg(rows, "wall_ms"), mean_error_mm=avg(rows, "distance_mm"),
                successful={k: avg(wins, k) for k in ("distance_mm", "steps", "rotation_deg", "time_s")})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--policy", type=Path, default=ROOT/"policy.pt")
    p.add_argument("--control", type=Path, default=ROOT/"control.pt")
    p.add_argument("--blind", type=Path, default=ROOT/"blind.pt")
    p.add_argument("--modes", choices=MODES, nargs="+", default=MODES)
    p.add_argument("--seed", type=int, default=11000000)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--workers", type=int, default=5)
    args = p.parse_args()
    if min(args.count, args.workers) < 1 or args.seed < 0 or len(set(args.modes)) != len(args.modes):
        p.error("Positive counts, nonnegative seed and unique modes required")
    args.output.mkdir(parents=True, exist_ok=False)
    samples = {m: [] for m in args.modes}
    jobs = [(s, args.modes) for s in range(args.seed, args.seed + args.count)]
    with ProcessPoolExecutor(args.workers, initializer=initialize,
                             initargs=(args.modes, args.policy, args.control, args.blind)) as pool, (
            args.output/"episodes.jsonl").open("w", encoding="utf-8") as log:
        for i, group in enumerate(pool.map(run, jobs), 1):
            log.write(json.dumps(group, allow_nan=False)+"\n")
            for m, row in group["results"].items():
                samples[m].append(row)
            if i % 50 == 0 or i == args.count:
                log.flush()
                print(i, {m: sum(r["success"] for r in rows) for m, rows in samples.items()},
                      flush=True)
    paired = {}
    for before, after in (("fixed", "single"), ("single", "multi"), ("control", "raw"),
                          ("blind", "raw"), ("raw", "guard"), ("guard", "multi"), ("multi", "combined"),
                          ("refine", "combined")):
        if before in samples and after in samples:
            paired[before+"_to_"+after] = paired_change(samples[before], samples[after], "success")
    save(args.output/"metrics.json", dict(seed=args.seed, count=args.count, workers=args.workers,
         policy=str(args.policy), control=str(args.control), blind=str(args.blind),
         tolerance_mm=TOLERANCE*1000,
         modes={k: summarize(v) for k, v in samples.items()}, paired=paired))


if __name__ == "__main__":
    main()
