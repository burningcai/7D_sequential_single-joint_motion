"""Audit online traces and compare paired planning plus execution estimates."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from math import isclose, isfinite
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .online1814 import FIXED_MS
from .phase1814 import BUDGET, CLOCK, DATA, METHODS, REPEATS, groups, settings, write_json
from .report18 import DRAWS, bootstrap

METRICS = ("ms", "total_s", "combined_s", "commands", "rotation_deg", "checks", "error_mm")


def verify(item, row, repeat, methods=METHODS):
    if (row["seed"] != item["seed"] or row["robot"] != item["robot"]
            or row["repeat"] != repeat or set(row["results"]) != set(methods)):
        raise ValueError("Unpaired trial")
    start = item["scene"]["angles"]
    for method, r in row["results"].items():
        trace, path, ms, deadline = r["trace"], r["path"], r["ms"], r["deadline_ms"]
        if (not isfinite(ms) or ms < 0 or not 0 < deadline <= BUDGET
                or bool(trace) != (path is not None) or (not trace and "combined_s" in r)
                or (method == "first" and len(trace) > 1)):
            raise ValueError("Invalid query budget or outcome")
        if not trace:
            continue
        prev, cost = 0., float("inf")
        for t, s in trace:
            if (not prev <= t <= min(ms, deadline) or not isfinite(s) or s < 0
                    or (method != "sparse" and s >= cost)):
                raise ValueError("Invalid incumbent trace")
            prev, cost = t, s
        if method == "fixed" and deadline != min(BUDGET, trace[0][0]+FIXED_MS):
            raise ValueError("Incorrect fixed stopping window")
        actual = CLOCK.cost(start, path)
        if (not 0 <= r["error_mm"] <= 1. or len(path) != r["commands"] or len(path) > 32
                or any(not isclose(r[k], v, rel_tol=0., abs_tol=1e-10) for k, v in actual.items())
                or not isclose(cost, r["total_s"], rel_tol=0., abs_tol=1e-7)
                or (r["lower_s"] or 0.) > r["total_s"]+1e-7
                or r["combined_s"] != r["total_s"]+ms/1000):
            raise ValueError("Inconsistent execution or combined time")


def read(source, followup=False):
    blobs = {}

    def load(name):
        raw = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        blobs[name] = raw.replace(b"\r\n", b"\n")
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in blobs[name].splitlines()]
        return json.loads(blobs[name])

    cfg = load("config.json")
    methods, inputs, cfg_expected = METHODS, groups(), settings()
    seen = set()
    if followup:
        from .guard1814 import METHODS as follow_methods, protocol
        methods, cfg_expected = follow_methods, protocol()
        prior = [v for items in inputs.values() for v in items]
        seen = {v["seed"] for v in prior}
        scenes = {json.dumps(v["scene"], sort_keys=True) for v in prior}
        new = load("scenes.jsonl")
        expected = [(name, cfg_expected["base"]+i*100000+j)
                    for i, name in enumerate(("panda", "iiwa", "ur5e"))
                    for j in range(cfg_expected["per_robot"])]
        for item, (name, seed) in zip(new, expected, strict=True):
            scene = json.dumps(item["scene"], sort_keys=True)
            if (item["robot"] != name or item["seed"] != seed or item["group"] != "position"
                    or "fixed_target" in item or scene in scenes):
                raise ValueError("Invalid follow-up cohort")
            scenes.add(scene)
        inputs = {"repeat": new}
    if load("settings.json") != cfg_expected:
        raise ValueError("Changed protocol, solver or development inputs")
    cohorts = {}
    for group, items in inputs.items():
        runs = [load(f"{group}{i}.jsonl") for i in REPEATS]
        cohort = []
        for item, *rows in zip(items, *runs, strict=True):
            if item["seed"] in seen:
                raise ValueError("Repeated scenario")
            seen.add(item["seed"])
            for i, row in zip(REPEATS, rows, strict=True):
                verify(item, row, i, methods)
            cohort.append((item, rows))
        cohorts[group] = cohort
    if cfg != {k: sha256(v).hexdigest() for k, v in blobs.items() if k != "config.json"}:
        raise ValueError("Changed trial logs")
    return cohorts, blobs


def values(rows, method):
    return [r["results"][method] for r in rows]


def solved(r):
    return r["path"] is not None


def average(rows, method):
    return np.mean([[v[k] for k in METRICS] for v in values(rows, method)], axis=0)


def describe(cohort, methods_used=METHODS):
    common = [(item, rows) for item, rows in cohort
              if all(solved(r) for row in rows for r in row["results"].values())]
    if not common:
        raise ValueError("No common scene")
    methods = {}
    for method in methods_used:
        queries = [r for _, rows in cohort for r in values(rows, method)]
        paired = np.array([average(rows, method) for _, rows in common])
        timing = [r["ms"] for r in queries]
        methods[method] = dict(
            successes=[sum(solved(rows[i]["results"][method]) for _, rows in cohort)
                       for i in range(len(REPEATS))],
            all_repeats=sum(all(map(solved, values(rows, method))) for _, rows in cohort),
            mean_ms=float(np.mean(timing)), p95_ms=float(np.percentile(timing, 95)),
            max_ms=max(timing), over_cap=sum(t > BUDGET for t in timing),
            last_after_cap=sum(solved(r) and r["trace"][-1][0] > BUDGET for r in queries),
            max_error_mm=max(r["error_mm"] for r in queries if solved(r)),
            stops=dict(Counter(r["stop"] for r in queries)),
            common=dict(zip(METRICS, paired.mean(axis=0).tolist())),
            std_combined_s=float(paired[:, 2].std(ddof=1)),
            p95_combined_s=float(np.percentile(paired[:, 2], 95)))
    return dict(scenes=len(cohort), common=len(common), methods=methods)


def contrast(cohort, ref, alt):
    # Paired differences are positive when the alternative saves time.
    robots, diff, seeds, baseline = [], [], [], []
    discordant = [0, 0]
    for item, rows in cohort:
        a, b = values(rows, ref), values(rows, alt)
        for x, y in zip(a, b, strict=True):
            discordant[0] += solved(x) and not solved(y)
            discordant[1] += solved(y) and not solved(x)
        if all(map(solved, a+b)):
            base = average(rows, ref)
            baseline.append(base[2])
            diff.append(base-average(rows, alt))
            robots.append(item["robot"])
            seeds.append(item["seed"])
    data = np.asarray(diff)
    ci = bootstrap(data[:, :3], robots, np.random.default_rng(1814))
    gain = data[:, 2]
    return dict(ref=ref, alt=alt, common=len(seeds), only_ref=discordant[0], only_alt=discordant[1],
                savings={key: dict(mean=float(data[:, i].mean()), ci95=ci[i])
                         for i, key in enumerate(METRICS[:3])},
                relative_pct=float(100*gain.mean()/np.mean(baseline)),
                median_s=float(np.median(gain)), wins_10ms=int(sum(gain > .01)),
                losses_10ms=int(sum(gain < -.01)), best_seed=seeds[int(gain.argmax())],
                worst_seed=seeds[int(gain.argmin())])


def analyze(cohorts):
    all_rows = [pair for group in cohorts.values() for pair in group]
    by_robot = {robot: describe([p for p in all_rows if p[0]["robot"] == robot])
                for robot in sorted({item["robot"] for item, _ in all_rows})}
    return dict(draws=DRAWS, all=describe(all_rows), robots=by_robot,
                groups={k: describe(c) for k, c in cohorts.items()},
                comparisons={m: contrast(all_rows, m, "adaptive") for m in METHODS if m != "adaptive"})


def followup_summary(cohorts):
    from .guard1814 import METHODS as methods
    cohort = cohorts["repeat"]
    extensions = sum(r["results"]["guard"]["extensions"] > 0 for _, rows in cohort for r in rows)
    pairs = {m: contrast(cohort, m, "guard") for m in methods if m != "guard"}
    strongest = pairs["adaptive"]["best_seed"]
    rest = [x for x in cohort if x[0]["seed"] != strongest]
    return dict(draws=DRAWS, all=describe(cohort, methods), extended=extensions,
                comparisons=pairs, without_largest_gain=contrast(rest, "adaptive", "guard"))


def export(source, output, followup=False):
    if source.is_file():
        with ZipFile(source) as z:
            cohorts, blobs = read(z, followup)
    else:
        cohorts, blobs = read(source, followup)
    summary = followup_summary(cohorts) if followup else analyze(cohorts)
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for k, v in blobs.items():
            z.writestr(k, v)
    write_json(output/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"logs.zip")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--followup", action="store_true")
    args = p.parse_args()
    export(args.input, args.output, args.followup)
