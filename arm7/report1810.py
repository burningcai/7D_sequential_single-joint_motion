"""Verify and summarize raw Phase 18.10 logs, pairing results only within a task."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .boxes187 import travel
from .phase1810 import (BUDGET, DATA, FOLLOWUP, FOLLOWUP_BASE, LIMIT, METHODS, PER_ROBOT, REPEATS, ROBOTS,
                        SOURCE, records, settings, write_json)
from .report18 import DRAWS, paired, won

CONTRASTS = (("first8", "first64"), ("first8", "joint64"), ("first64", "joint64"),
             ("direct64", "joint64"), ("batch64", "joint64"))


def check(item, m, r, *, attempt_limit=LIMIT):
    fixed = item.get("fixed_target")
    limit = 0 if fixed is not None else (8 if m == "first8" else attempt_limit)
    if (m != r["method"] or not 0 <= r["attempts"] <= limit or not 0 <= r["ms"]
            or (fixed is not None and r["first_target"] != fixed)
            or won(r) != ("path" in r) or won(r) != bool(r["updates"])):
        raise ValueError("Bad query or attempt count")
    if not won(r):
        if r["first_ms"] is not None or r["target"] is not None or "first" in r:
            raise ValueError("Unexpected path on failure")
        return
    first = r["first"]
    if (first["ms"] != r["first_ms"]
            or not 0 <= first["ms"] <= r["best_ms"] <= min(BUDGET, r["ms"])
            or (len(r["path"]), r["audit"]["rotation_deg"]) > (first["commands"], first["rotation_deg"]+1e-7)
            or first["commands"] != len(first["path"])
            or not isclose(first["rotation_deg"], first["audit"]["rotation_deg"], abs_tol=1e-7, rel_tol=0.)):
        raise ValueError("Late or regressing incumbent")
    start = np.array(item["scene"]["angles"])
    for e in (first, r):
        g, a, path = e["target"], e["audit"], e["path"]
        q = start.copy()
        for joint, angle in path:
            if not 1 <= joint <= len(q):
                raise ValueError("Invalid joint")
            q[joint-1] = angle
        if (a["status"] != "pass" or not 0 <= a["error_mm"] <= 1.
                or not 0 <= e["attempt"] <= r["attempts"] or not 0 <= e["extra"] <= 2
                or e["extra"] != len(path)-np.count_nonzero(np.abs(start-g) > 1e-10)
                or not np.allclose(q, g, rtol=0., atol=1e-8)
                or not len(path) == a["commands"] <= 32
                or not isclose(travel(start, path), a["rotation_deg"], abs_tol=1e-7, rel_tol=0.)
                or (fixed is not None and g != fixed)
                or (fixed is None and not e["attempt"])
                or (m == "direct64" and e["extra"])
                or (m in ("first8", "first64") and not np.allclose(g, r["first_target"], atol=1e-8, rtol=0.))):
            raise ValueError("Inconsistent path or endpoint")


def read(source):
    blobs = {}

    def load(name):
        raw = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        blobs[name] = raw.replace(b"\r\n", b"\n")
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in blobs[name].splitlines()]
        return json.loads(blobs[name])

    cfg, meta = load("config.json"), load("settings.json")
    followup = meta["base"] == FOLLOWUP_BASE
    if any(meta[k] != v for k, v in settings(followup).items() if k not in ("numpy", "mujoco", "code")):
        raise ValueError("Study settings have changed")
    dev, fresh = records(SOURCE), load("fresh.jsonl")
    items = {"followup": fresh} if followup else {"dev": dev, "fresh": fresh}
    seen = {r["seed"] for r in dev}
    counts = Counter(r["robot"] for r in fresh)
    if counts != {robot: PER_ROBOT for robot in ROBOTS}:
        raise ValueError("Unbalanced robot counts")
    for item in fresh:
        lo = meta["base"]+100000*list(ROBOTS).index(item["robot"])
        if (item["seed"] in seen or not lo <= item["seed"] < lo+50000
                or "fixed_target" in item or item["group"] != "position"):
            raise ValueError("Invalid new position task")
        seen.add(item["seed"])
    trials = {}
    for group, scenes in items.items():
        prefix = "fresh" if followup else group
        runs = [load(f"{prefix}{i}.jsonl") for i in REPEATS]
        for item, *rows in zip(scenes, *runs, strict=True):
            methods = ("joint64",) if "fixed_target" in item else meta["methods"]
            goals = []
            for row in rows:
                if (any(row[k] != item[k] for k in ("seed", "robot", "group"))
                        or set(row["results"]) != set(methods)):
                    raise ValueError("Unpaired scene")
                for m, r in row["results"].items():
                    check(item, m, r)
                    if r["first_target"] is not None:
                        goals.append(r["first_target"])
            if any(g != goals[0] for g in goals):
                raise ValueError("IK streams disagree on the first endpoint")
        trials[group] = runs
    if cfg != {k: hashlib.sha256(v).hexdigest() for k, v in blobs.items() if k != "config.json"}:
        raise ValueError("Archive checksum mismatch")
    return items, trials, blobs


def summarize(runs, method):
    rows = [[e["results"][method] for e in run] for run in runs]
    flat = [r for row in rows for r in row]
    wins = [r for r in flat if won(r)]
    errors = [r["audit"]["error_mm"] for r in wins]
    return dict(verified=[sum(map(won, row)) for row in rows],
                robots={name: [sum(won(e["results"][method]) for e in run if e["robot"] == name)
                               for run in runs] for name in ROBOTS},
                by_ms={str(t): [sum(won(r) and r["first_ms"] <= t for r in row) for row in rows]
                       for t in (50, 100, 200)},
                failures=dict(Counter(r["status"] for r in flat if not won(r))),
                no_target=sum(r["first_target"] is None for r in flat),
                switches=sum(r["first"]["attempt"] != r["attempt"] for r in wins),
                later_endpoint=sum(not np.allclose(r["target"], r["first_target"], rtol=0., atol=1e-8)
                                   for r in wins),
                extra=dict(Counter(str(r["extra"]) for r in wins)),
                mean_ms=float(np.mean([r["ms"] for r in flat])),
                mean_checks=float(np.mean([r["checks"] for r in flat])),
                mean_attempts=float(np.mean([r["attempts"] for r in flat])),
                mean_screened=float(np.mean([r["screened"] for r in flat])),
                p95_first_ms=float(np.percentile([r["first_ms"] for r in wins], 95)),
                over_201=sum(r["ms"] > 201 for r in flat), max_ms=max(r["ms"] for r in flat),
                max_error_mm=max(errors), mean_error_mm=float(np.mean(errors)))


def analyze(trials):
    rng = np.random.default_rng(1810)
    summary = dict(ms=BUDGET, draws=DRAWS)
    for cohort, all_rows in trials.items():
        runs = [[r for r in row if r["group"] == "position"] for row in all_rows]
        comparisons = {}
        methods = FOLLOWUP if cohort == "followup" else METHODS
        contrasts = [(m, "guard64") for m in FOLLOWUP[:-1]] if cohort == "followup" else CONTRASTS
        for a, b in contrasts:
            result = paired(runs, a, b, rng)
            for key in ("travel_lower", "travel_higher"):
                result[key] = len(result.get(key, []))
            comparisons[a+"_"+b] = result
        summary[cohort] = dict(n=len(runs[0]), methods={m: summarize(runs, m) for m in methods},
                               comparisons=comparisons)
    if "dev" in trials:
        fixed = [[r for r in row if r["group"] == "blocked"] for row in trials["dev"]]
        summary["fixed"] = dict(n=len(fixed[0]), joint64=summarize(fixed, "joint64"))
    return summary


def export(source, output):
    if source.is_file():
        with ZipFile(source) as z:
            _, trials, blobs = read(z)
    else:
        _, trials, blobs = read(source)
    summary = analyze(trials)
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for key, data in blobs.items():
            z.writestr(key, data)
    write_json(output/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"logs.zip")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    export(args.input, args.output)
