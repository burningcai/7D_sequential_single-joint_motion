"""Native-geometry control experiment with sampled DFS, RRT and Phase 14 fixed offsets."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from types import SimpleNamespace

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .compare13 import coalesce
from .controller import Arm, Collision
from .native17 import STEP, native_model, replay
from .phase14 import mean, propose
from .robots17 import ROBOTS
from .sets17 import COUNTS, DATA

METHODS = ("dfs", "rrt", "fixed_any")


def trial(item, ms):
    name, layout = item["robot"], item["scene"]
    fixed = item.get("fixed_target")
    out = dict(seed=item["seed"], robot=name, group=item["group"], results={})
    try:
        arm = Arm(model=native_model(name, layout, controller=True), home=layout["angles"])
    except Collision:
        return dict(out, invalid="start")
    if fixed is not None:
        try:
            arm.reset(fixed)
        except Collision:
            return dict(out, invalid="end")
    arm.reset(goal=layout["goal"])
    # Only the sampled edge interface is available. No interval bounds.
    checker = SimpleNamespace(arm=arm, can_execute_from=arm.can_execute_from, nodes=0, queries=0)
    independent = native_model(name, layout)
    order = list(METHODS)
    np.random.default_rng(item["seed"]+100000000).shuffle(order)
    for method in order:
        r, path = propose(item["seed"], method, checker, ms, fixed_target=fixed)
        if path is not None:
            r["path"] = coalesce(layout["angles"], path)
            r["audit"] = replay(independent, layout, r)
            r["status"] = r["audit"]["status"]
            q = np.array(layout["angles"])
            travel = 0.
            for j, t in r["path"]:
                travel += abs(t-q[j-1])
                q[j-1] = t
            r.update(commands=len(r["path"]), rotation_deg=float(travel))
        out["results"][method] = r
    targets = [r["target"] for r in out["results"].values() if r["target"] is not None]
    if any(t != targets[0] for t in targets):
        raise RuntimeError("Different native endpoints")
    return out


def summarize(rows):
    stats = {}
    for k in METHODS:
        values = [r["results"][k] for r in rows if k in r["results"]]
        stats[k] = dict(status=dict(Counter(x["status"] for x in values)),
                        ms=mean(values, "ms"), checks=mean(values, "checks"))
    common = [r["results"] for r in rows if r["results"] and all(
        r["results"][k]["status"] == "pass" for k in ("rrt", "fixed_any"))]
    paired = {k: {key: mean([r[k] for r in common], key) for key in ("commands", "rotation_deg")}
              for k in ("rrt", "fixed_any")}
    return dict(count=len(rows), invalid=dict(Counter(r["invalid"] for r in rows if "invalid" in r)),
                methods=stats, both=len(common), paired=paired)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"dev.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--ms", type=float, default=200.)
    args = p.parse_args()
    if not np.isfinite(args.ms) or args.ms <= 0:
        p.error("Expected a positive finite budget")
    items = [r for r in records(args.input) if r["robot"] in ROBOTS]
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(partial(trial, ms=args.ms), items))
    freeze(args.output/"episodes.jsonl", rows)
    results = {name: {g: summarize([r for r in rows if r["group"] == g and
                                    (name == "all" or r["robot"] == name)]) for g in COUNTS}
               for name in (*ROBOTS, "all")}
    print(results["all"])
    write_json(args.output/"native_plan.json", dict(ms=args.ms, workers=4, step_deg=STEP,
               mujoco=mj.__version__, sha256=fingerprint(args.input), results=results))


if __name__ == "__main__":
    main()
