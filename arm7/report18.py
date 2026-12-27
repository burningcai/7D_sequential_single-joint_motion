"""Validate the five paired Phase 18 logs and summarize by independent scene."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .audit12 import fingerprint, records, write_json
from .phase18 import CORE, METHODS, SOURCE
from .sets175 import COUNTS, ROBOTS

SCHEDULE = {50: (1,), 200: (1, 2, 3), 500: (1,)}
CONTRASTS = (("grid_first", "grid_any"), ("continuous_first", "continuous_any"),
             ("grid_first", "continuous_first"), ("grid_any", "continuous_any"),
             ("grid_any", "dense_any"), ("dense_any", "continuous_any"),
             ("continuous_any", "warm"), ("rrt", "warm"))
DRAWS = 5000


def load_runs(source):
    expected = records(SOURCE)
    digest = fingerprint(SOURCE)
    files, runs = {}, {}
    signature = None
    for budget, repeats in SCHEDULE.items():
        runs[budget] = []
        for repeat in repeats:
            prefix = f"b{budget}-r{repeat}/"
            for name in ("config.json", "episodes.jsonl"):
                key = prefix+name
                files[key] = (source.read(key) if isinstance(source, ZipFile)
                              else (source/key).read_bytes()).replace(b"\r\n", b"\n")
            config = json.loads(files[prefix+"config.json"])
            blob = files[prefix+"episodes.jsonl"]
            methods = METHODS if budget == 200 else CORE
            if (config["sha256"] != digest or config["log_sha256"] != hashlib.sha256(blob).hexdigest()
                    or config["ms"] != budget or config["repeat"] != repeat
                    or tuple(config["methods"]) != methods):
                raise ValueError("Inconsistent run "+prefix)
            settings = {k: config[k] for k in ("resolution_deg", "epsilon_deg", "step_deg",
                                              "workers", "mujoco", "numpy")}
            if signature is not None and settings != signature:
                raise ValueError("Numerical or execution settings differ")
            signature = settings
            rows = [json.loads(line) for line in blob.splitlines()]
            for r, item in zip(rows, expected, strict=True):
                if (any(r[k] != item[k] for k in ("seed", "robot", "group"))
                        or set(r["results"]) != set(methods)):
                    raise ValueError("Incomplete or unpaired scene log")
                for k, result in r["results"].items():
                    if k != result["method"] or (won(result) and
                            (result["audit"]["status"] != "pass" or result["first_ms"] > budget
                             or result["audit"]["error_mm"] > 1. or len(result["path"]) > 32)):
                        raise ValueError("Invalid result in "+prefix)
            runs[budget].append(rows)
    for entries in zip(*(t for trials in runs.values() for t in trials), strict=True):
        goals = [v["target"] for e in entries for v in e["results"].values() if v["target"] is not None]
        if any(g != goals[0] for g in goals):
            raise ValueError("Endpoints differ across runs")
    return runs, files, signature


def won(result):
    return result["status"] == "verified"


def summarize(values):
    flat = [v for row in values for v in row]
    wins = [v for v in flat if won(v)]
    return dict(verified=[sum(map(won, row)) for row in values],
                stops=dict(Counter(r["stop"] for r in flat)),
                failures=dict(Counter(r["status"] for r in flat if not won(r))),
                time_with_path=sum(v["stop"] == "time" for v in wins),
                mean_ms=float(np.mean([r["ms"] for r in flat])),
                checks=float(np.mean([r["checks"] for r in flat])),
                unknown=sum(r["unknown"] for r in flat),
                mid_sequence=sum(bool(v["move"]) and v["move"]["insert"] > 1 for v in wins))


def bootstrap(values, robots, rng):
    """Resample whole scenes within each robot. Columns are paired differences."""
    samples = np.asarray(values, float)
    draws = np.zeros((DRAWS, samples.shape[1]))
    for name in ROBOTS:
        part = samples[np.asarray(robots) == name]
        if len(part):
            idx = rng.integers(len(part), size=(DRAWS, len(part)))
            draws += part[idx].sum(axis=1)
    return np.percentile(draws/len(samples), [2.5, 97.5], axis=0).T.tolist()


def paired(trials, ref, alt, rng):
    delta, names, matched, subset, seeds = [], [], [], [], []
    discordant = []
    for trial in trials:
        pairs = [(r["results"][ref], r["results"][alt]) for r in trial]
        discordant.append(dict(only_ref=sum(won(a) and not won(b) for a, b in pairs),
                               only_alt=sum(won(b) and not won(a) for a, b in pairs),
                               both=sum(won(a) and won(b) for a, b in pairs)))
    for repeats in zip(*trials, strict=True):
        pairs = [(r["results"][ref], r["results"][alt]) for r in repeats]
        names.append(repeats[0]["robot"])
        delta.append(np.mean([[100*(won(b)-won(a)), b["ms"]-a["ms"]] for a, b in pairs], axis=0))
        if all(won(a) and won(b) for a, b in pairs):
            def metrics(r):
                return [r["audit"]["commands"], r["audit"]["rotation_deg"], r["first_ms"]]
            matched.append(np.mean([[metrics(a), metrics(b)] for a, b in pairs], axis=0))
            subset.append(names[-1])
            seeds.append(repeats[0]["seed"])
    ci = bootstrap(delta, names, rng)
    result = dict(ref=ref, alt=alt, counts=discordant, common_all=len(matched))
    for i, key in enumerate(("success_pp", "ms")):
        result[key] = dict(delta=float(np.mean(delta, axis=0)[i]), ci95=ci[i])
    if matched:
        data = np.array(matched)
        diff = data[:, 1]-data[:, 0]
        bounds = bootstrap(diff, subset, rng)
        for i, key in enumerate(("commands", "rotation_deg", "first_ms")):
            result[key] = dict(ref=float(data[:, 0, i].mean()), alt=float(data[:, 1, i].mean()),
                               delta=float(diff[:, i].mean()), ci95=bounds[i])
        result["travel_lower"] = [s for s, d in zip(seeds, diff) if d[1] < -1e-6]
        result["travel_higher"] = [s for s, d in zip(seeds, diff) if d[1] > 1e-6]
    return result


def summarize_group(trials, rng):
    methods = {}
    for k in METHODS:
        if k not in trials[0][0]["results"]:
            continue
        entry = summarize([[r["results"][k] for r in trial] for trial in trials])
        entry["robots"] = {robot: [sum(won(r["results"][k]) for r in trial if r["robot"] == robot)
                                    for trial in trials] for robot in ROBOTS}
        methods[k] = entry
    pairs = [paired(trials, a, b, rng) for a, b in CONTRASTS if a in methods and b in methods]
    return dict(count=len(trials[0]), methods=methods, pairs=pairs)


def report(runs, settings):
    rng = np.random.default_rng(1801)
    output = {}
    for ms, trials in runs.items():
        output[str(ms)] = {group: summarize_group(
            [[r for r in trial if r["group"] == group] for trial in trials], rng) for group in COUNTS}
    return dict(settings=settings, source=fingerprint(SOURCE), draws=DRAWS, results=output)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Run folder or archived logs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.input.is_file():
        with ZipFile(args.input) as archive:
            runs, files, settings = load_runs(archive)
    else:
        runs, files, settings = load_runs(args.input)
    result = report(runs, settings)
    args.output.mkdir(parents=True, exist_ok=False)
    if args.input.is_dir():
        with ZipFile(args.output/"logs.zip", "x", compression=ZIP_DEFLATED) as archive:
            for name, data in files.items():
                archive.writestr(name, data)
    write_json(args.output/"summary.json", result)


if __name__ == "__main__":
    main()
