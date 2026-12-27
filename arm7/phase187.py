"""Development study of continuous K=2 angle refinement, conditioned on split joints."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import isclose
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .baselines import Budget
from .boxes187 import BoxSearch
from .phase175 import validate
from .phase18 import SOURCE, NativeArc, native_model, placed

PREVIOUS = Path("examples/phase186")
INPUTS = (SOURCE, PREVIOUS/"summary.json", PREVIOUS/"audit.json")
MODES = ("cold", "fixed", "reorder")
EPSILON = .5
WIDTH = .002
MAX_CELLS = 5000
TIME_MS = 60000


def cases():
    summary = json.loads(INPUTS[1].read_text(encoding="utf8"))
    audits = json.loads(INPUTS[2].read_text(encoding="utf8"))
    if summary["source_sha256"] != fingerprint(SOURCE) or audits.keys() != summary["doubles"].keys():
        raise ValueError("Mismatched development inputs")
    items = {str(r["seed"]): r for r in records(SOURCE)}
    out = []
    for key, trials in summary["doubles"].items():
        source = next(r for r in trials if r["repeat"] == 1)
        audit = audits[key]
        item = items[key]
        if (audit["seed"] != item["seed"] or audit["robot"] != item["robot"] or
                item.get("fixed_target", audit["target"]) != audit["target"]):
            raise ValueError("Development case mismatch")
        out.append((item, audit["target"], source, audit["excluded"]))
    return out


def trial(case, *, ms=TIME_MS, refine=True):
    item, goal, source, excluded = case
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    replay_model = native_model(item["robot"], item["scene"])
    path = source["path"]
    order = [j for j, _ in path]
    axes = [j for i, j in enumerate(order) if j in order[i+1:]]
    old = validate(item, "previous", NativeArc(arm), replay_model, dict(target=goal), path)
    if not isclose(old["audit"]["rotation_deg"], source["rotation_deg"], abs_tol=1e-8):
        raise ValueError("Inconsistent reference path")
    results = {}
    for mode in MODES:
        arc = NativeArc(arm)
        initial = None if mode == "cold" else path
        search = BoxSearch(arc, goal, axes, order=None if mode == "reorder" else order,
                           incumbent=initial)
        before_queries = arc.queries
        before_unknown = arc.unknown
        meter = arm.meter = Budget(ms=ms)
        try:
            info = search.run(epsilon=EPSILON, width=WIDTH, max_cells=MAX_CELLS, refine=refine)
        finally:
            elapsed = meter.elapsed
            arm.meter = None
        solution = info.pop("path")
        info.update(ms=elapsed, checks=meter.checks, unknown=arc.unknown-before_unknown,
                    distance_queries=arc.queries-before_queries, target=goal)
        if solution is not None:
            validate(item, mode, arc, replay_model, info, solution)
            if not isclose(info["audit"]["rotation_deg"], info["upper_deg"], abs_tol=1e-8):
                raise ValueError("Invalid upper bound")
            info["saved_deg"] = source["rotation_deg"]-info["upper_deg"]
            info["order_changed"] = order != [j for j, _ in info["path"]]
        elif info["stop"] == "excluded":
            raise AssertionError("Known feasible route was excluded")
        results[mode] = info
    return dict(seed=item["seed"], robot=item["robot"], group=item["group"], axes=axes,
                fewer_excluded=excluded, reference=old, results=results)


def summarize(rows, ms=TIME_MS):
    summary = {}
    for mode in MODES:
        data = [r["results"][mode] for r in rows]
        solved = [r for r in data if r.get("status") == "verified"]
        summary[mode] = dict(
            verified=len(solved), bounded=sum(r["stop"] == "bounded" for r in data),
            improved=sum(r["saved_deg"] > 1e-8 for r in solved),
            changed=sum(r["order_changed"] for r in solved),
            mean_saved_deg=float(np.mean([r["saved_deg"] for r in solved])) if solved else None,
            median_ms=float(np.median([r["ms"] for r in data])),
            max_gap_deg=max((r["gap_deg"] for r in solved), default=None),
            max_error_mm=max((r["audit"]["error_mm"] for r in solved), default=None))
    return dict(n=len(rows), epsilon_deg=EPSILON, width_deg=WIDTH, max_cells=MAX_CELLS,
                time_ms=ms, methods=summary)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New directory for all development cases")
    mode.add_argument("--seed", type=int, help="Inspect one Phase 18.6 K=2 development path")
    parser.add_argument("--workers", type=int, default=3)
    parser.add_argument("--ms", type=int, default=TIME_MS, help="Per-mode offline search limit")
    parser.add_argument("--no-refine", action="store_true", help="Disable local upper bound refinement")
    args = parser.parse_args()
    evaluate = partial(trial, ms=args.ms, refine=not args.no_refine)
    if args.ms <= 0:
        parser.error("Positive time limit required")
    inputs = cases()
    if args.seed is not None:
        case = next((c for c in inputs if c[0]["seed"] == args.seed), None)
        if case is None:
            parser.error("Expected a Phase 18.6 K=2 development seed")
        print(json.dumps(evaluate(case), indent=2, allow_nan=False))
        return
    if args.workers < 1:
        parser.error("Positive worker count required")
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(evaluate, inputs):
            rows.append(row)
            print(row["seed"], [(m, v["stop"], round(v.get("saved_deg", 0.), 3))
                                for m, v in row["results"].items()], flush=True)
    log = args.output/"episodes.jsonl"
    freeze(log, rows)
    summary = summarize(rows, args.ms)
    summary.update(inputs={p.as_posix(): fingerprint(p) for p in INPUTS},
                   log_sha256=fingerprint(log), workers=args.workers, refine=not args.no_refine,
                   mujoco=mj.__version__, numpy=np.__version__)
    write_json(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
