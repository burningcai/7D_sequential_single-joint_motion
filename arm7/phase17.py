"""Cross-robot transfer of single-joint search on frozen capsule scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache, partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import Verifier, fingerprint, freeze, records, write_json
from .controller import MODEL
from .intervals import ArcChecker
from .phase14 import evaluate_scene, mean, summarize
from .propagate15 import Propagation
from .robots17 import NAMES, ROBOTS, SOURCES, audit_fk, robot_scene
from .sets17 import COUNTS, DATA, RESOLUTION

METHODS = ("dfs", "rrt", "warm")


@lru_cache(maxsize=len(NAMES))
def models(name):
    return (ArcChecker(robot_scene(name), resolution=RESOLUTION),
            Verifier(robot_scene(name)))


def evaluate(item, method, ms):
    arc, verifier = models(item["robot"])
    layout = item["scene"]
    arc.scene.place(layout["angles"], layout["goal"], layout["obstacles"])
    fixed = item.get("fixed_target")
    if (fixed is not None) != (item["group"] == "blocked"):
        raise ValueError("Inconsistent task and target")
    row = evaluate_scene(item, method, arc, verifier, ms, fixed_target=fixed,
                         search_factory=Propagation if method == "warm" else None)
    if row["status"] == "rejected":
        raise RuntimeError(f"Replay failed for {item['seed']} {method}: {row}")
    return row


def trial(item, ms, repeat):
    order = list(METHODS)
    np.random.default_rng(item["seed"]+100000000*repeat).shuffle(order)
    results = {method: evaluate(item, method, ms) for method in order}
    goals = [r["target"] for r in results.values() if r["target"] is not None]
    if any(g != goals[0] for g in goals):
        raise RuntimeError("Different IK endpoints")
    if item["group"] == "blocked" and results["dfs"]["status"] == "verified":
        raise RuntimeError("Direct solution found in screened group")
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], results=results)


def report(rows):
    methods = summarize(rows)["methods"]
    paired = ("rrt", "warm")
    both = [row["results"] for row in rows if all(
        row["results"][k]["status"] == "verified" for k in paired)]
    common = {k: {key: mean([pair[k]["audit"] for pair in both], key)
                  for key in ("commands", "rotation_deg", "motion_s")} for k in paired}
    return dict(count=len(rows), methods=methods, both=len(both), common=common)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"dev.jsonl")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--output", type=Path)
    p.add_argument("--ms", type=float, default=200.)
    p.add_argument("--workers", type=int, default=4)
    p.add_argument("--repeat", type=int, default=1, help="Method order seed index")
    p.add_argument("--method", choices=METHODS, help="Single scene only (default warm)")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if not np.isfinite(args.ms) or args.ms <= 0 or min(args.workers, args.repeat) < 1:
        p.error("Expected positive finite budgets, workers and repeat index")
    items = records(args.input)
    if args.seed is not None:
        item = next((r for r in items if r["seed"] == args.seed), None)
        if item is None:
            p.error("Seed missing from input")
        row = evaluate(item, args.method or "warm", args.ms)
        if item["robot"] in ROBOTS and row["status"] == "verified":
            from .native17 import native_model, replay
            layout = item["scene"]
            row["native"] = replay(native_model(item["robot"], layout), layout, row)
        print(json.dumps(dict(seed=args.seed, robot=item["robot"], group=item["group"], **row),
                         indent=2, allow_nan=False), flush=True)
        if args.view and row["status"] == "verified":
            if row.get("native", {}).get("status", "pass") != "pass":
                p.error("Native contact detected. Skipping proxy playback.")
            from .demo import playback
            arm = models(item["robot"])[0].arm
            with playback(arm, True) as frame:
                arm.execute(row["path"], frame)
        return
    if args.view or args.method:
        p.error("--view and --method require --seed")
    if (len(items) != len(NAMES)*sum(COUNTS.values())
            or len({r["seed"] for r in items}) != len(items)
            or any(sum(r["robot"] == n and r["group"] == g for r in items) != size
                   for n in NAMES for g, size in COUNTS.items())):
        p.error("Expected a complete development suite")
    args.output.mkdir(parents=True, exist_ok=False)
    meta = dict(ms=args.ms, workers=args.workers, repeat=args.repeat, resolution=RESOLUTION,
                mujoco=mj.__version__, numpy=np.__version__, sha256=fingerprint(args.input),
                template_sha256=fingerprint(MODEL),
                sources={k: fingerprint(SOURCES/v[0]) for k, v in ROBOTS.items()},
                fk={k: audit_fk(k) for k in ROBOTS}, results={})
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = list(pool.map(partial(trial, ms=args.ms, repeat=args.repeat), items))
    freeze(args.output/"episodes.jsonl", rows)
    for name in NAMES:
        meta["results"][name] = {}
        for group in COUNTS:
            part = [r for r in rows if r["robot"] == name and r["group"] == group]
            stats = report(part)
            meta["results"][name][group] = stats
            print(name, group, {k: stats["methods"][k]["verified"] for k in METHODS})
    write_json(args.output/"metrics.json", meta)


if __name__ == "__main__":
    main()
