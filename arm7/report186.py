"""Check paired development logs, summarize by scene and audit the K=2 examples."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .audit12 import fingerprint, records, write_json
from .audit186 import audit
from .phase186 import BUDGET, METHODS, REPEATS, SHARE, SOURCE, WORKERS, pattern
from .report18 import DRAWS, paired, summarize, won
from .sets175 import COUNTS, ROBOTS


def check_trial(rows, expected):
    for r, item in zip(rows, expected, strict=True):
        if (any(r[k] != item[k] for k in ("seed", "robot", "group"))
                or set(r["results"]) != set(METHODS)):
            raise ValueError("Unpaired development log")
        for m, v in r["results"].items():
            if v["method"] != m or won(v) != ("audit" in v) or won(v) != ("path" in v):
                raise ValueError("Invalid audit record")
            if not won(v):
                continue
            if (v["audit"]["status"] != "pass" or not 0 <= v["audit"]["error_mm"] <= 1.
                    or not 0 <= v["first_ms"] <= BUDGET
                    or v["audit"]["commands"] != len(v["path"]) or len(v["path"]) > 32):
                raise ValueError("Invalid verified path")
            if m == "multi" and pattern(item["scene"]["angles"], v["target"], v["path"]) != (
                    v["extra"], v["pattern"]):
                raise ValueError("Inconsistent split count")


def read_runs(source):
    expected = records(SOURCE)
    files, runs = {}, []
    settings = None
    for i in REPEATS:
        def read(name):
            key = f"r{i}/{name}"
            blob = source.read(key) if isinstance(source, ZipFile) else (source/key).read_bytes()
            files[key] = blob.replace(b"\r\n", b"\n")
            return files[key]

        cfg = json.loads(read("config.json"))
        blob = read("episodes.jsonl")
        if settings is None:
            settings = {k: cfg[k] for k in ("numpy", "mujoco")}
        if cfg != dict(**settings, input_sha256=fingerprint(SOURCE), repeat=i, ms=BUDGET,
                       workers=WORKERS, methods=list(METHODS), share=SHARE,
                       log_sha256=hashlib.sha256(blob).hexdigest()):
            raise ValueError("Settings or log digest mismatch")
        rows = [json.loads(line) for line in blob.splitlines()]
        check_trial(rows, expected)
        runs.append(rows)
    for item, group in zip(expected, zip(*runs, strict=True), strict=True):
        goals = [v["target"] for r in group for v in r["results"].values() if v["target"] is not None]
        if any(g != goals[0] or g != item.get("fixed_target", g) for g in goals):
            raise ValueError("Mismatched endpoints")
    return runs, files


def analyze(runs):
    rng = np.random.default_rng(1860)
    groups = {}
    for group in ("all", *COUNTS):
        trials = [[r for r in trial if group == "all" or r["group"] == group] for trial in runs]
        methods = {}
        for m in METHODS:
            entry = summarize([[r["results"][m] for r in trial] for trial in trials])
            entry["robots"] = {robot: [sum(won(r["results"][m]) for r in trial if r["robot"] == robot)
                                        for trial in trials] for robot in ROBOTS}
            methods[m] = entry
        comparisons = {m: paired(trials, m, "multi", rng) for m in ("warm", "rrt_opt")}
        groups[group] = dict(n=len(trials[0]), methods=methods, comparisons=comparisons)

    doubles = {}
    pruning = []
    for i, trial in enumerate(runs, 1):
        switched = [r["results"]["multi"] for r in trial if "pairs" in r["results"]["multi"]]
        pruning.append(dict(switched=len(switched), skipped=sum(v["skipped"] for v in switched),
                            pairs=sum(v["pairs"] for v in switched),
                            patterns=dict(Counter(v["pattern"] for v in switched if won(v)))))
        for r in trial:
            v = r["results"]["multi"]
            if v.get("extra") == 2:
                doubles.setdefault(str(r["seed"]), []).append(dict(
                    repeat=i, pattern=v["pattern"], single_stop=v["single_stop"],
                    warm=won(r["results"]["warm"]), rrt_opt=won(r["results"]["rrt_opt"]),
                    first_ms=v["first_ms"], path=v["path"], **v["audit"]))
    return dict(source_sha256=fingerprint(SOURCE), ms=BUDGET, share=SHARE, draws=DRAWS,
                groups=groups, pruning=pruning, doubles=doubles)


def audit_doubles(runs, summary):
    items = {item["seed"]: item for item in records(SOURCE)}
    targets = {r["seed"]: r["results"]["multi"]["target"] for run in runs for r in run
               if r["results"]["multi"].get("extra") == 2}
    results = {}
    for key in summary["doubles"]:
        result = audit(items[int(key)], targets[int(key)])
        print(key, result.get("reason", "excluded"), round(result["ms"]), flush=True)
        results[key] = result
    return results


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path, help="Three development runs or their ZIP")
    p.add_argument("--output", required=True, type=Path, help="New report directory")
    args = p.parse_args()
    if args.input.is_file():
        with ZipFile(args.input) as archive:
            runs, files = read_runs(archive)
    else:
        runs, files = read_runs(args.input)
    summary = analyze(runs)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for key, data in files.items():
            z.writestr(key, data)
    write_json(args.output/"summary.json", summary)
    write_json(args.output/"audit.json", audit_doubles(runs, summary))
