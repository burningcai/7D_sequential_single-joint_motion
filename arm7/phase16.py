"""Oracle diagnostics and paired online evaluations for learning-guided search."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
import math
from pathlib import Path

import numpy as np

from . import phase15
from .audit12 import fingerprint, freeze, records, write_json
from .guide16 import Guided, oracle
from .phase14 import SOURCES, mean

DATA = Path("examples/phase16")
ORACLES = ("baseline", "joint", "angle", "timing", "path")
ONLINE = ("baseline", "frequency", "mlp", "distribution", "schedule")


def init(options):
    global args, experts, model
    args = options
    phase15.init(options)
    experts = {}
    model = None
    if args.oracle:
        for case in records(Path("examples/phase15/hard.jsonl")):
            r = case["results"]["warm"]
            if r.get("bounded") and r.get("move"):
                experts[case["seed"]] = r
    if not args.oracle and any(k != "baseline" for k in args.methods):
        from .learn16 import Predictor
        model = Predictor(args.weights)


def evaluate(item, mode):
    solver = None

    def create(arc, target, **kwargs):
        nonlocal solver
        advisor = None
        if mode != "baseline":
            if args.oracle:
                expert = experts[item["seed"]]
                if expert["target"] != target.tolist():
                    raise ValueError("Mismatched oracle endpoint")
                advisor = lambda _: oracle(expert, mode)
            else:
                advisor = lambda p: model.hint(p, mode)
        solver = Guided(arc, target, advisor=advisor, **kwargs)
        return solver

    row = phase15.evaluate(item, "warm", factory=create)
    row["method"] = mode
    if row["status"] == "rejected":
        raise RuntimeError(f"Postcheck failed at {item['seed']}")
    if solver is not None and solver.entry_ms is not None:
        if args.output is None:
            row.update(ranked_joints=[int(j)+1 for j in solver.hint.order],
                       proposed_angle_deg=solver.hint.angle, timing_masks=solver.hint.timing)
        row.update(entry_ms=solver.entry_ms, predict_ms=solver.predict_ms,
                   initial_ms=solver.exit_ms-solver.entry_ms, propagation_ms=row["ms"]-solver.exit_ms)
    return row


def trial(item):
    modes = list(args.methods)
    np.random.default_rng(item["seed"]+args.repeat*100000000).shuffle(modes)
    runs = {m: evaluate(item, m) for m in modes}
    targets = [r["target"] for r in runs.values() if r["target"] is not None]
    if any(t != targets[0] for t in targets):
        raise ValueError("Mismatched endpoints")
    for r in runs.values():
        if r["status"] == "verified":
            for other in runs.values():
                if (other.get("lower_deg") or 0.) > r["audit"]["rotation_deg"]+1e-7:
                    raise ValueError("Contradictory bounds")
    return dict(seed=item["seed"], results=runs)


def summarize(rows):
    report = phase15.summarize(rows)
    report.pop("paired_deg")
    for mode, stats in report["methods"].items():
        data = [row["results"][mode] for row in rows]
        splits = [r for r in data if "entry_ms" in r]
        bounded = [r for r in data if r.get("bounded")]
        stats.update(splits=len(splits), nodes=mean(data, "nodes"),
                     mean_to_bound_ms=mean(bounded, "ms"), **{
                         k: mean(splits, k) for k in ("entry_ms", "initial_ms", "predict_ms",
                                                      "propagation_ms", "probes")})
        if "baseline" in report["methods"]:
            common = [r["results"] for r in rows if all(r["results"][m]["status"]=="verified"
                                                        for m in (mode, "baseline"))]
            stats["paired"] = dict(count=len(common), **{
                m: dict(first_ms=mean([r[m] for r in common], "first_ms"),
                        rotation_deg=mean([r[m]["audit"] for r in common], "rotation_deg"))
                for m in (mode, "baseline")})
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--oracle", action="store_true")
    p.add_argument("--output", type=Path)
    p.add_argument("--seed", type=int, default=11000074)
    p.add_argument("--weights", type=Path, default=DATA/"joint.npz")
    p.add_argument("--methods", nargs="+")
    p.add_argument("--groups", nargs="+", choices=tuple(SOURCES), default=["hard"])
    p.add_argument("--ms", type=float)
    p.add_argument("--epsilon", type=float, default=.5)
    p.add_argument("--repeat", type=int, default=1)
    p.add_argument("--workers", type=int, default=4)
    options = p.parse_args()
    allowed = ORACLES if options.oracle else ONLINE
    options.methods = options.methods or allowed
    if options.ms is None:
        options.ms = 2000. if options.oracle else 200.
    if (not set(options.methods).issubset(allowed) or len(options.methods) != len(set(options.methods))
            or options.oracle and options.groups != ["hard"] or min(options.repeat, options.workers) < 1
            or not math.isfinite(options.ms) or options.ms <= 0
            or not math.isfinite(options.epsilon) or options.epsilon < 1e-6):
        p.error("Check methods, budgets and oracle cohort")
    init(options)
    if options.output is None:
        item = next((r for g in options.groups for r in records(SOURCES[g]) if r["seed"] == options.seed), None)
        if item is None or options.oracle and options.seed not in experts:
            p.error("Seed outside selected cohort")
        print(json.dumps(trial(item), indent=2, allow_nan=False))
        return
    root = options.output
    root.mkdir(parents=True, exist_ok=False)
    result = {}
    with ProcessPoolExecutor(options.workers, initializer=init, initargs=(options,)) as pool:
        for g in options.groups:
            cases = [r for r in records(SOURCES[g]) if not options.oracle or r["seed"] in experts]
            rows = list(pool.map(trial, cases))
            freeze(root/(g+".jsonl"), rows)
            result[g] = dict(sha256=fingerprint(SOURCES[g]), **summarize(rows))
            print(g, {k: (v["verified"], v["bounded"]) for k, v in result[g]["methods"].items()}, flush=True)
    config = dict(vars(options), output=str(root), weights=None if model is None else str(options.weights))
    write_json(root/"metrics.json", dict(config=config, report=result))


if __name__ == "__main__":
    main()
