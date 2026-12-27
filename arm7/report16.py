"""Aggregate timing repetitions by scene before the paired bootstrap."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit12 import records, write_json


def interval(delta, rng):
    means = delta[rng.integers(len(delta), size=(5000, len(delta)))].mean(1)
    return dict(mean=float(delta.mean()), ci95=np.percentile(means, [2.5, 97.5]).tolist())


def split_times(trials):
    result = []
    methods = ("baseline", "mlp")
    for s in sorted(trials[0]):
        if not all(t[s][k]["status"] == "verified" and t[s][k]["move"]
                   for k in methods for t in trials):
            continue
        times = {k: float(np.mean([t[s][k]["first_ms"] for t in trials])) for k in methods}
        result.append(dict(seed=s, **times))
    return result


def plot(groups):
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 440">',
           '<rect width="940" height="440" rx="12" fill="#f7f9fc"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="14" fill="#213651">',
           '<text x="36" y="36" font-weight="600" font-size="21">Time to first solution · split paths</text>']
    for index, (group, data) in enumerate(groups.items()):
        limit = max(20, 20*int(np.ceil(max(max(r["baseline"], r["mlp"]) for r in data)/20)))
        left = 72+index*454
        scale = 290/limit
        wins = sum(r["mlp"] < r["baseline"] for r in data)
        svg.append(f'<text x="{left}" y="70">{group.capitalize()} · faster in {wins}/{len(data)}</text>')
        for v in range(0, limit+1, 20):
            x, y = left+scale*v, 376-scale*v
            svg.append(f'<path d="M{x} 86 V376 M{left} {y} h290" stroke="#d6e1e9"/>')
            svg.append(f'<text x="{x}" y="398" text-anchor="middle">{v}</text>')
            svg.append(f'<text x="{left-8}" y="{y+5}" text-anchor="end">{v}</text>')
        svg.append(f'<path d="M{left} 376 l290 -290" stroke="#8098a9" stroke-dasharray="4 5"/>')
        for r in data:
            x, y = left+scale*r["baseline"], 376-scale*r["mlp"]
            color = "#007973" if r["mlp"] < r["baseline"] else "#be5025"
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.8" fill="{color}" opacity=".74">'
                       f'<title>Seed {r["seed"]}</title></circle>')
        svg.append(f'<text x="{left+145}" y="425" text-anchor="middle">Baseline (ms)</text>')
        svg.append(f'<text transform="translate({left-43},231) rotate(-90)" text-anchor="middle">MLP (ms)</text>')
    return "\n".join(svg+['</g></svg>'])+"\n"


def compare(trials):
    seeds = sorted(trials[0])
    methods = sorted(trials[0][seeds[0]])
    if any(sorted(run) != seeds or any(sorted(data) != methods for data in run.values())
           for run in trials):
        raise ValueError("Need identical scenes and methods")
    rng = np.random.default_rng(1606)
    report = {}
    for m in methods:
        data = [t[s][m] for t in trials for s in seeds]
        wins = [v for v in data if v["status"] == "verified"]
        result = dict(verified=[sum(t[s][m]["status"]=="verified" for s in seeds) for t in trials],
                      bounded=[sum(t[s][m].get("bounded", False) for s in seeds) for t in trials],
                      rotation_deg=float(np.mean([v["audit"]["rotation_deg"] for v in wins])) if wins else None)
        for k in ("ms", "first_ms", "predict_ms", "nodes", "checks", "distance_queries",
                  "initial_ms", "propagation_ms", "probes"):
            values = [r[k] for r in data if r.get(k) is not None]
            result[k] = float(np.mean(values)) if values else None
        result["savings"] = {}
        for ref in ("baseline", "frequency"):
            if m == ref or ref not in methods:
                continue
            paired = {}
            for key in ("ms", "first_ms"):
                ids = [s for s in seeds if key == "ms" or all(
                    t[s][name]["status"] == "verified" for name in (ref, m) for t in trials)]
                if not ids:
                    continue
                delta = np.asarray([[t[s][ref][key]-t[s][m][key] for t in trials] for s in ids])
                paired[key] = dict(count=len(ids), **interval(delta.mean(1), rng))
            result["savings"][ref] = paired
        report[m] = result
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, nargs="+", required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--plot", type=Path)
    args = p.parse_args()
    metrics = [json.loads((root/"metrics.json").read_text()) for root in args.input]
    def signature(m):
        return (m["config"]["epsilon"], m["config"]["ms"], m["config"]["oracle"],
                {g: v["sha256"] for g, v in m["report"].items()})
    if any(signature(m) != signature(metrics[0]) for m in metrics):
        p.error("Inconsistent settings or cohorts")
    report, points = {}, {}
    for group in metrics[0]["report"]:
        trials = []
        for root, info in zip(args.input, metrics):
            data = {r["seed"]: r["results"] for r in records(root/(group+".jsonl"))}
            if len(data) != info["report"][group]["count"]:
                p.error("Incomplete trial")
            trials.append(data)
        report[group] = compare(trials)
        if args.plot:
            points[group] = split_times(trials)
    if args.plot:
        if len(points) != 2 or not all(points.values()):
            p.error("Plot expects two nonempty groups with baseline and MLP split paths")
        write_json(args.plot.with_suffix(".json"), points)
        args.plot.write_text(plot(points), encoding="utf8")
    write_json(args.output, report)


if __name__ == "__main__":
    main()
