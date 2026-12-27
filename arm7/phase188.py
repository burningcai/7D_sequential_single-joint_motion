"""Offline lexicographic check of all allocations on the Phase 18.7 development cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import json
from math import isclose
from pathlib import Path

import mujoco as mj
import numpy as np

from .allpairs188 import AllPairs, allocation
from .audit12 import fingerprint, freeze, records, write_json
from .audit186 import ActiveAxes
from .baselines import Budget, Exhausted
from .compare187 import DATA as PREVIOUS, load
from .exclude15 import verify
from .phase187 import EPSILON, INPUTS, WIDTH, NativeArc, cases, native_model, placed, validate

DATA = Path("examples/phase188")
SOURCES = (*INPUTS, PREVIOUS/"episodes.jsonl", PREVIOUS/"summary.json")
TIME_MS = 90000
CELLS = 50000
AUDIT_MS = 30000


def inputs():
    audits = json.loads(INPUTS[2].read_text(encoding="utf8"))
    out = []
    for (item, goal, _, excluded), row in zip(cases(), load(PREVIOUS), strict=True):
        prior = row["results"]["reorder"]
        if (item["seed"] != row["seed"] or prior["target"] != goal
                or prior["status"] != "verified" or prior["stop"] != "bounded"):
            raise ValueError("Unmatched development inputs")
        shorter = audits[str(item["seed"])].get("warm_4000ms")
        if not excluded and (not shorter or shorter["target"] != goal or shorter["status"] != "verified"):
            raise ValueError("Expected a verified shorter path")
        out.append((item, goal, prior, None if excluded else shorter))
    return out


def count_check(arm, goal, max_extra=None):
    g = np.asarray(goal, float)
    view = ActiveAxes(NativeArc(arm), g)
    meter = arm.meter = Budget(ms=AUDIT_MS)
    try:
        result = verify(view, g[view.ids], max_extra=max_extra)
        meter.tick()
    except Exhausted:
        result = dict(excluded=False, reason="time")
    finally:
        arm.meter = None
    if not result["excluded"]:
        raise RuntimeError(f"Lower command count or cost not excluded: {result}")
    return dict(**result, max_extra_deg=max_extra, checks=meter.checks, ms=meter.elapsed)


def trial(case, *, ms=TIME_MS, deep=True):
    item, goal, prior, shorter = case
    arm = placed(item["robot"], item["scene"], goal)
    arc = NativeArc(arm)
    independent = native_model(item["robot"], item["scene"])
    d = int(np.count_nonzero(abs(arm.degrees-goal) > 1e-10))
    result = dict(seed=item["seed"], robot=item["robot"], group=item["group"],
                  target=goal, active=d, reference_deg=prior["audit"]["rotation_deg"],
                  reference_commands=prior["audit"]["commands"])
    if shorter is not None:
        # The K=1 verifier checks direct reachability before applying the travel cap.
        validate(item, "one", arc, independent, result, shorter["path"])
        if result["audit"]["commands"] != d+1:
            raise ValueError("Expected exactly one spare command")
        upper = result["audit"]["rotation_deg"]
        extra = upper-float(sum(abs(arm.degrees-goal)))-EPSILON
        proof = count_check(arm, goal, extra)
        result.update(k=1, stop="bounded", axes=allocation(result["path"]), families=[],
                      upper_deg=upper, lower_deg=upper-EPSILON, gap_deg=EPSILON,
                      count_check=proof, search_ms=0., cells=0)
        return result

    proof = count_check(arm, goal)
    solver = AllPairs(arc, goal, prior["path"], deep=deep)
    queries, unknown = arc.queries, arc.unknown
    meter = arm.meter = Budget(ms=ms)
    try:
        info = solver.run(epsilon=EPSILON, width=WIDTH, max_cells=CELLS)
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    path = info.pop("path")
    result.update(**info, k=2, count_check=proof, search_ms=elapsed, checks=meter.checks,
                  unknown=arc.unknown-unknown, distance_queries=arc.queries-queries)
    validate(item, "all", arc, independent, result, path)
    if (result["audit"]["commands"] != d+2 or allocation(result["path"]) != result["axes"]
            or not isclose(result["upper_deg"], result["audit"]["rotation_deg"], abs_tol=1e-8)):
        raise ValueError("Inconsistent verified path")
    result.update(saved_deg=result["reference_deg"]-result["upper_deg"],
                  min_saved_deg=max(0., prior["lower_deg"]-result["upper_deg"]))
    return result


def summarize(rows):
    pairs = [r for r in rows if r["k"] == 2]
    families = [f for r in pairs for f in r["families"]]
    return dict(cases=len(rows), k2=len(pairs), allocations=len(families),
                bounded=sum(r["stop"] == "bounded" for r in rows),
                changed=sum(r["axes"] != r["initial_axes"] for r in pairs),
                mean_saved_deg=float(np.mean([r["saved_deg"] for r in pairs])) if pairs else None,
                median_saved_deg=float(np.median([r["saved_deg"] for r in pairs])) if pairs else None,
                strict_improvements=sum(r["min_saved_deg"] > 0 for r in pairs),
                median_search_ms=float(np.median([r["search_ms"] for r in pairs])) if pairs else None,
                max_error_mm=max(r["audit"]["error_mm"] for r in rows),
                cells=sum(f["cells"] for f in families), checks=sum(f["checks"] for f in families))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--ms", type=int, default=TIME_MS)
    parser.add_argument("--basic-probes", action="store_true",
                        help="Use only the Phase 18.7 sweep witnesses")
    args = parser.parse_args()
    run = partial(trial, ms=args.ms, deep=not args.basic_probes)
    if min(args.workers, args.ms) <= 0:
        parser.error("Positive worker count and time required")
    tasks = inputs()
    if args.seed is not None:
        case = next((c for c in tasks if c[0]["seed"] == args.seed), None)
        if case is None:
            parser.error("Unknown development seed")
        print(json.dumps(run(case), indent=2, allow_nan=False))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(max_workers=args.workers) as pool:
        rows = []
        for row in pool.map(run, tasks):
            print(row["seed"], row["stop"], row["axes"], round(row["gap_deg"], 4),
                  row["cells"], round(row["search_ms"]), flush=True)
            rows.append(row)
    log = args.output/"episodes.jsonl"
    freeze(log, rows)
    summary = dict(results=summarize(rows), ms=args.ms, audit_ms=AUDIT_MS, workers=args.workers,
                   max_cells=CELLS, width_deg=WIDTH, epsilon_deg=EPSILON,
                   deep_probes=not args.basic_probes,
                   inputs={p.as_posix(): fingerprint(p) for p in SOURCES},
                   log_sha256=fingerprint(log), mujoco=mj.__version__, numpy=np.__version__)
    write_json(args.output/"summary.json", summary)


if __name__ == "__main__":
    main()
