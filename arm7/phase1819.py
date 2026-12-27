"""200 ms fixed-endpoint ablation on 168 blocked development scenes."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .anytime189 import CachedArc, plan as previous
from .audit12 import fingerprint, freeze, write_json
from .phase175 import validate
from .phase1816 import NativeArc, WORKERS, cases, native_model, placed
from .phase1817 import refined, signature as previous_signature
from .schedule1819 import VARIANTS, plan

METHODS = ("anytime", *VARIANTS, "refined")
SCHEDULE = ((200, 1), (200, 2), (200, 3))


def signature():
    cfg = previous_signature()
    for name in ("phase1819", "schedule1819"):
        cfg["code"][name] = fingerprint(Path(__file__).with_name(name+".py"))
    cfg.update(methods=list(METHODS), schedule=list(map(list, SCHEDULE)))
    return cfg


def solve(method, arc, target, seed, ms):
    if method == "refined":
        return refined(arc, target, seed, ms)
    if method == "anytime":
        raw = previous(arc, seed, ms=ms, fixed_target=target)
        if raw["target"] != target:
            raise ValueError("Unexpected endpoint")
        row = dict(ms=raw["elapsed_ms"], stop=raw["stop"], checks=raw["checks"])
        events = raw["events"]
    else:
        row = plan(arc, target, variant=method, ms=ms)
        events = row.pop("events")
    row.update(first_ms=None, best_ms=None)
    if not events:
        return row, None
    # A tighter bound may be published without a new path.
    last = events[-1]
    best = next(e for e in events if e["path"] == last["path"])
    row.update(first_ms=events[0]["ms"], best_ms=best["ms"], stage=best["stage"],
               first_deg=events[0]["upper_deg"], first_extra=events[0]["extra"],
               extra=last["extra"], min_extra=last["min_extra"], upper_deg=last["upper_deg"])
    return row, last["path"]


def trial(case, *, repeat, ms):
    group, item = case
    target, seed = item["fixed_target"], item["seed"]+100000000*repeat
    model = native_model(item["robot"], item["scene"])
    arm = placed(item["robot"], item["scene"], target)
    order = list(METHODS)
    np.random.default_rng([seed, 1819]).shuffle(order)
    results = {}
    for method in order:
        row, path = solve(method, CachedArc(arm), target, seed, ms)
        row.update(target=target, status="no_plan")
        if path is not None:
            if not 0 <= row["first_ms"] <= row["best_ms"] <= ms:
                raise ValueError("Late incumbent")
            validate(item, method, NativeArc(arm), model, row, path)
            if method != "refined" and abs(row["audit"]["rotation_deg"]-row["upper_deg"]) > 1e-7:
                raise ValueError("Published cost differs from replay")
        results[method] = row
    return dict(seed=item["seed"], group=group, robot=item["robot"], repeat=repeat,
                budget=ms, results=results)


def run(output):
    output.mkdir(parents=True, exist_ok=False)
    cfg = dict(settings=signature(), mujoco=mj.__version__, numpy=np.__version__, logs={})
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for ms, repeat in SCHEDULE:
            rows = list(pool.map(partial(trial, repeat=repeat, ms=ms), cases(ms)))
            path = output/f"b{ms}-r{repeat}.jsonl"
            freeze(path, rows)
            cfg["logs"][path.name] = fingerprint(path)
            write_json(output/"config.json", cfg)
            print(path.name, {m: sum("path" in r["results"][m] for r in rows)
                              for m in METHODS}, flush=True)
    if cfg["settings"] != signature():
        raise ValueError("Source changed during evaluation")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New directory for the full schedule")
    mode.add_argument("--seed", type=int, help="Single blocked development scene")
    args = parser.parse_args()
    if args.output:
        run(args.output)
    else:
        case = next((c for c in cases(200) if c[1]["seed"] == args.seed), None)
        if case is None:
            parser.error("Expected a blocked development seed")
        print(json.dumps(trial(case, repeat=1, ms=200), indent=2, allow_nan=False))
