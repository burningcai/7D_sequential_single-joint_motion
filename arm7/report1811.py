"""Rebuild paired statistics for sparse endpoint planning from immutable run logs."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .phase1811 import (BASE, BUDGET, DATA, METHODS, PER_ROBOT, REPEATS, ROBOTS, dev,
                        settings, write_json)
from .report18 import DRAWS, bootstrap, paired, won
from .report1810 import check, summarize
from .sparse1811 import LIMIT


def verify(item, row):
    if (set(row["results"]) != set(METHODS)
            or any(row[k] != item[k] for k in ("robot", "seed", "group"))):
        raise ValueError("Unpaired position task")
    start = np.asarray(item["scene"]["angles"])
    n = len(start)
    lb = row["lower"]
    masks = row["possible_small_masks"]
    if (lb not in (1, 2, 3) or lb != min([len(mask) for mask in masks]+[3])
            or any(not 1 <= len(mask) <= 2 or mask != sorted(set(mask))
                   or min(mask) < 1 or max(mask) > n for mask in masks)):
        raise ValueError("Invalid geometric bound")
    for method, result in row["results"].items():
        sparse = method.startswith("sparse")
        check(item, method, result, attempt_limit=LIMIT+2*(2**n-2) if sparse else LIMIT)
        if sparse and (result["lower"] not in (lb, None)
                       or not 0 <= result["attempts"]-result["sparse_attempts"] <= LIMIT):
            raise ValueError("Inconsistent IK budget or bound")
        if not won(result):
            continue
        for event in (result["first"], result):
            moved = list(np.flatnonzero(np.abs(start-event["target"]) > 1e-10)+1)
            if len(moved) < lb or (len(moved) <= 2 and moved not in masks):
                raise ValueError("Endpoint contradicts geometric exclusions")
            if not sparse:
                continue
            masked = event["attempt"] > result["attempts"]-result["sparse_attempts"]
            if masked and method == "sparse_direct" and event["extra"]:
                raise ValueError("Unexpected sparse detour in direct ablation")
            if event is result:
                mask = result["support"]
                if (masked != (mask is not None) or (masked and (
                        mask != sorted(set(mask)) or not 0 < len(mask) < n
                        or min(mask) < 1 or max(mask) > n or not set(moved).issubset(mask)))):
                    raise ValueError("Inconsistent sparse endpoint support")


def read(source):
    blobs = {}

    def load(name):
        raw = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        blobs[name] = raw.replace(b"\r\n", b"\n")
        if name.endswith(".jsonl"):
            return [json.loads(line) for line in blobs[name].splitlines()]
        return json.loads(blobs[name])

    config, meta = load("config.json"), load("settings.json")
    expected = json.loads(json.dumps(settings()))
    if any(meta[k] != v for k, v in expected.items() if k not in ("numpy", "mujoco", "code")):
        raise ValueError("Wrong benchmark configuration")
    items = {"dev": dev(), "fresh": load("fresh.jsonl")}
    seen = set()
    trials = {}
    for group, scenes in items.items():
        if Counter(i["robot"] for i in scenes) != {name: PER_ROBOT for name in ROBOTS}:
            raise ValueError("Unbalanced cohorts")
        runs = [load(f"{group}{i}.jsonl") for i in REPEATS]
        for item, *rows in zip(scenes, *runs, strict=True):
            seed = item["seed"]
            lo = BASE+list(ROBOTS).index(item["robot"])*100000
            if (item["group"] != "position" or "fixed_target" in item or seed in seen
                    or (group == "fresh" and not lo <= seed < lo+50000)):
                raise ValueError("Bad position cohort")
            seen.add(seed)
            for row in rows:
                verify(item, row)
                if row["possible_small_masks"] != rows[0]["possible_small_masks"]:
                    raise ValueError("Unstable geometric exclusions")
                dense = row["results"]["first64"]["first_target"]
                if dense is not None and any(r["first_target"] != dense for r in row["results"].values()
                                             if r["first_target"] is not None):
                    raise ValueError("Inconsistent first IK target")
        trials[group] = runs
    if config != {k: sha256(v).hexdigest() for k, v in blobs.items() if k != "config.json"}:
        raise ValueError("Changed logs")
    return items, trials, blobs


def metrics(runs, method):
    result = summarize(runs, method)
    pairs = [(r, r["results"][method]) for rows in runs for r in rows if won(r["results"][method])]
    wins = [r for _, r in pairs]
    result.update(mean_commands=float(np.mean([len(r["path"]) for r in wins])),
                  mean_deg=float(np.mean([r["audit"]["rotation_deg"] for r in wins])),
                  command_hist=dict(Counter(str(len(r["path"])) for r in wins)),
                  moved_hist=dict(Counter(str(len(r["path"])-r["extra"]) for r in wins)),
                  sparse_used=sum(r.get("support") is not None for r in wins),
                  sparse_detours=sum(r.get("support") is not None and r["extra"] > 0 for r in wins),
                  tight=[sum(won(r["results"][method]) and len(r["results"][method]["path"]) == r["lower"]
                             for r in rows) for rows in runs],
                  over_200=sum(r["results"][method]["ms"] > BUDGET for rows in runs for r in rows))
    return result


def analyze(trials):
    rng = np.random.default_rng(1811)
    out = dict(ms=BUDGET, draws=DRAWS)
    for group, runs in trials.items():
        comparisons = {}
        for m in METHODS[:-1]:
            c = paired(runs, m, "sparse", rng)
            for k in ("travel_lower", "travel_higher"):
                c[k] = len(c[k])
            changes = Counter()
            errors, robots = [], []
            for reps in zip(*runs, strict=True):
                pairs = [(r["results"][m], r["results"]["sparse"]) for r in reps]
                if all(won(a) and won(b) for a, b in pairs):
                    errors.append(np.mean([[a["audit"]["error_mm"], b["audit"]["error_mm"]]
                                           for a, b in pairs], axis=0))
                    robots.append(reps[0]["robot"])
                    diff = sum(len(b["path"])-len(a["path"]) for a, b in pairs)
                    changes["fewer" if diff < 0 else "more" if diff > 0 else "equal"] += 1
            c["command_changes"] = dict(changes)
            if errors:
                a, b = np.asarray(errors).T
                ci = bootstrap((b-a)[:, None], robots, np.random.default_rng(1812))[0]
                c["error_mm"] = dict(ref=float(a.mean()), alt=float(b.mean()),
                                     delta=float((b-a).mean()), ci95=ci)
            comparisons[m] = c
        out[group] = dict(n=len(runs[0]), lower_hist=dict(Counter(str(r["lower"]) for r in runs[0])),
                          methods={m: metrics(runs, m) for m in METHODS}, comparisons=comparisons)
    return out


def export(source, output):
    if source.is_file():
        with ZipFile(source) as z:
            _, trials, blobs = read(z)
    else:
        _, trials, blobs = read(source)
    summary = analyze(trials)
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for k, v in blobs.items():
            z.writestr(k, v)
    write_json(output/"summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"logs.zip")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    export(args.input, args.output)
