"""Recompute matched effects without pooling repetitions as independent scenes."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .audit12 import write_json
from .optimize185 import cost, waypoints
from .phase1817 import METHODS, SCHEDULE, cases, signature
from .report18 import bootstrap, paired, won
from .robots17 import ROBOTS


def check(row, group, item, ms, repeat):
    if ((row["seed"], row["robot"], row["group"], row["budget"], row["repeat"])
            != (item["seed"], item["robot"], group, ms, repeat)
            or set(row["results"]) != set(METHODS)):
        raise ValueError("Unpaired run")
    start = np.array(item["scene"]["angles"])
    for method, r in row["results"].items():
        if (r["target"] != item["fixed_target"] or r["status"] not in ("verified", "no_plan")
                or not 0 <= r["ms"] < np.inf or r["checks"] < 0):
            raise ValueError("Wrong target or invalid measurements")
        if method == "refined" and not (0 <= r["refine_ms"] <= r["ms"]
                and 0 <= r["calls"] <= r["solutions"] <= r["restarts"]
                and 0 <= r["improvements"] <= r["tweaks"]):
            raise ValueError("Invalid refinement accounting")
        if not won(r):
            if (r["first_ms"] is not None or r["best_ms"] is not None
                    or any(k in r for k in ("path", "audit", "before", "raw"))):
                raise ValueError("Inconsistent failure")
            continue
        a = r["audit"]
        if (not 0 <= r["first_ms"] <= r["best_ms"] <= min(ms, r["ms"])
                or a["status"] != "pass" or not 0 <= a["error_mm"] <= 1
                or not 1 <= len(r["path"]) == a["commands"] <= 32):
            raise ValueError("Late or unverified path")
        paths = [(r["path"], a["rotation_deg"])]
        if method != "anytime":
            key = "before" if method == "refined" else "raw"
            paths.append((r[key], r[key+"_deg"]))
            if len(r[key]) < len(r["path"]) or r[key+"_deg"]+1e-8 < a["rotation_deg"]:
                raise ValueError("Post-processing increased cost")
        for path, degrees in paths:
            if (any(not 1 <= j <= len(start) for j, _ in path)
                    or not isclose(cost(start, path)[1], degrees, rel_tol=0., abs_tol=1e-8)
                    or not np.allclose(waypoints(start, path)[-1], r["target"], rtol=0, atol=1e-8)):
                raise ValueError("Inconsistent path geometry")


def load(source):
    def get(name):
        blob = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        return blob.replace(b"\r\n", b"\n")

    files = {"config.json": get("config.json")}
    cfg = json.loads(files["config.json"])
    if (cfg["settings"] != signature()
            or set(cfg["logs"]) != {f"b{ms}-r{i}.jsonl" for ms, i in SCHEDULE}):
        raise ValueError("Incomplete experiment or changed inputs")
    runs = {}
    for ms, i in SCHEDULE:
        name = f"b{ms}-r{i}.jsonl"
        blob = files[name] = get(name)
        if hashlib.sha256(blob).hexdigest() != cfg["logs"][name]:
            raise ValueError("Log fingerprint mismatch")
        rows = [json.loads(line) for line in blob.splitlines()]
        for row, (group, item) in zip(rows, cases(ms), strict=True):
            check(row, group, item, ms, i)
        runs.setdefault(ms, []).append(rows)
    return runs, files


def matched(trials, methods, equal=False):
    """Match by scene in every repetition, optionally holding N equal within each run."""
    for block in zip(*trials, strict=True):
        records = [[r["results"][m] for m in methods] for r in block]
        if not all(won(v) for pair in records for v in pair):
            continue
        if equal and any(len({len(v["path"]) for v in pair}) != 1 for pair in records):
            continue
        yield block[0]["robot"], block[0]["seed"], np.mean([
            [[v["audit"]["commands"], v["audit"]["rotation_deg"], v["first_ms"]] for v in pair]
            for pair in records], axis=0)


def fixed_count(trials, methods, rng):
    blocks = list(matched(trials, methods, equal=True))
    if not blocks:
        return dict(n=0)
    names, seeds, metrics = zip(*blocks)
    values = np.array(metrics)[:, :, 1]
    before, after = values[:, -2:].T
    diff = after-before
    result = dict(n=len(names), degrees=dict(zip(methods, values.mean(axis=0).tolist())),
                  delta=float(diff.mean()), ci95=bootstrap(diff[:, None], names, rng)[0],
                  median=float(np.median(diff)), less=int((diff < -1e-6).sum()),
                  more=int((diff > 1e-6).sum()), tied=int((abs(diff) <= 1e-6).sum()))
    if len(methods) == 3:
        result["scenes"] = [dict(seed=s, robot=n, degrees=vals.tolist())
                            for s, n, vals in zip(seeds, names, values)]
        result["refinement_delta"] = float(np.mean(before-values[:, 0]))
    return result


def stats(trials, rng):
    all_rows = [r for batch in trials for r in batch]
    common = list(matched(trials, METHODS))
    result = dict(n=len(trials[0]), repeats=len(trials), common_all=len(common),
                  methods={}, contrasts={}, equal_all=fixed_count(trials, METHODS, rng))
    for i, m in enumerate(METHODS):
        flat = [r["results"][m] for r in all_rows]
        entry = dict(verified=[sum(won(r["results"][m]) for r in batch) for batch in trials],
                     robots={name: [sum(won(r["results"][m]) for r in batch if r["robot"] == name)
                                    for batch in trials] for name in ROBOTS},
                     mean_ms=float(np.mean([v["ms"] for v in flat])),
                     mean_checks=float(np.mean([v["checks"] for v in flat])),
                     late=sum(r["results"][m]["ms"] > r["budget"] for r in all_rows),
                     max_ms=max(v["ms"] for v in flat))
        if common:
            entry["common"] = dict(zip(("commands", "rotation_deg", "first_ms"),
                                      np.mean([v[i] for _, _, v in common], axis=0).tolist()))
        if m in ("mann", "refined"):
            entry["restarts"] = float(np.mean([v["restarts"] for v in flat]))
        if m == "refined":
            wins = [r for r in flat if won(r)]
            for k in ("refine_ms", "calls", "tweaks"):
                entry[k] = float(np.mean([r[k] for r in flat]))
            entry["winning_paths"] = dict(n=len(wins),
                fewer=sum(len(r["path"]) < len(r["before"]) for r in wins),
                less_deg=sum(r["audit"]["rotation_deg"] < r["before_deg"]-1e-6 for r in wins))
        result["methods"][m] = entry
    for ref, alt in (("mann", "refined"), ("mann", "anytime"), ("refined", "anytime")):
        contrast = paired(trials, ref, alt, rng)
        contrast["equal"] = fixed_count(trials, (ref, alt), rng)
        result["contrasts"][ref+"_to_"+alt] = contrast
    return result


def extra_groups(trials):
    """Stratify the three-way match by observed excess moves, not a certified minimum."""
    changed = {item["seed"]: int(np.count_nonzero(
        np.abs(np.asarray(item["scene"]["angles"])-item["fixed_target"]) > 1e-10))
        for _, item in cases(200)}
    counts = {block[0]["seed"]: {len(r["results"]["anytime"].get("path", []))
                                 for r in block} for block in zip(*trials, strict=True)}
    groups = {}
    for robot, seed, values in matched(trials, METHODS, equal=True):
        lengths = counts[seed]
        key = str(next(iter(lengths))-changed[seed]) if len(lengths) == 1 else "mixed"
        groups.setdefault(key, []).append(dict(robot=robot, seed=seed,
            refined_deg=float(values[1, 1]), anytime_deg=float(values[2, 1]),
            saved_deg=float(values[1, 1]-values[2, 1])))
    return {key: dict(n=len(rows), mean_saved_deg=float(np.mean([r["saved_deg"] for r in rows])),
                      scenes=sorted(rows, key=lambda r: r["saved_deg"]))
            for key, rows in groups.items()}


def analyze(runs):
    rng = np.random.default_rng(1817)
    report = {str(ms): stats(runs[ms], rng) for ms in sorted(runs)}
    for key in ("original", "fresh"):
        report["200_"+key] = stats([[r for r in batch if r["group"] == key]
                                    for batch in runs[200]], rng)
    report["200"]["equal_all"]["by_extra"] = extra_groups(runs[200])
    return report


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.input.is_dir():
        runs, files = load(args.input)
    else:
        with ZipFile(args.input) as archive:
            runs, files = load(archive)
    summary = analyze(runs)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.output/"logs.zip", "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    write_json(args.output/"summary.json", summary)
    for group, data in summary.items():
        print(group, data["n"], {m: v["verified"] for m, v in data["methods"].items()})
