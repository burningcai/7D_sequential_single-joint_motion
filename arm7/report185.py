"""Paired, robot-stratified analysis and portable logs for Phase 18.5."""
import argparse
from collections import Counter
import hashlib
import json
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .audit12 import fingerprint, records, write_json
from .phase185 import METHODS, REPEATS, SOURCE, WORKERS, BUDGET
from .report18 import DRAWS, paired, won
from .robots17 import ROBOTS
from .sets185 import SIZES

DATA = Path("examples/phase185")
NAMES = ("rrt_first", *METHODS)
COMPARISONS = (("rrt_opt", "warm"), ("rrt_first", "rrt_opt"),
               ("rrt_first", "warm"), ("grid_any", "warm"))


def check_trial(rows, expected):
    for row, item in zip(rows, expected, strict=True):
        if (any(row[k] != item[k] for k in ("robot", "group", "seed"))
                or set(row["results"]) != set(NAMES)):
            raise ValueError("Mismatched scene or methods")
        values = row["results"]
        a, b = values["rrt_first"], values["rrt_opt"]
        if won(a) != won(b) or a["first_ms"] != b["first_ms"]:
            raise ValueError("RRT prefix mismatch")
        if won(a):
            if (b["audit"]["commands"] > a["audit"]["commands"]
                    or (b["audit"]["commands"] == a["audit"]["commands"]
                        and b["audit"]["rotation_deg"] > a["audit"]["rotation_deg"]+1e-7)):
                raise ValueError("Optimizer lost its incumbent")
        for k, v in values.items():
            if k != v["method"] or won(v) != ("audit" in v):
                raise ValueError("Invalid audit record")
            if won(v) and (v["first_ms"] > BUDGET or v["audit"]["status"] != "pass"
                           or v["audit"]["error_mm"] > 1. or len(v["path"]) > 32
                           or v["audit"]["commands"] != len(v["path"])):
                raise ValueError("Invalid verified path")


def read_runs(source, frozen):
    seal = json.loads((frozen/"seal.json").read_text(encoding="utf8"))
    test = frozen/"test.jsonl"
    if fingerprint(test) != seal["scenes"] or fingerprint(frozen/"protocol.json") != seal["protocol"]:
        raise ValueError("Test inputs changed")
    files = {}
    runs = {"test": [], "dev": []}
    for split, inputs, folders in (("test", test, [f"test/r{i}" for i in REPEATS]),
                                   ("dev", SOURCE, ["dev-final"])):
        expected = records(inputs)
        for i, folder in enumerate(folders, 1):
            def read(name):
                key = f"{folder}/{name}"
                blob = source.read(key) if isinstance(source, ZipFile) else (source/key).read_bytes()
                files[key] = blob.replace(b"\r\n", b"\n")
                return files[key]
            cfg = json.loads(read("config.json"))
            data = read("episodes.jsonl")
            if cfg != dict(input_sha256=fingerprint(inputs), repeat=i, ms=BUDGET,
                           workers=WORKERS, methods=list(METHODS),
                           log_sha256=hashlib.sha256(data).hexdigest()):
                raise ValueError(f"Inconsistent run {folder}")
            rows = [json.loads(line) for line in data.splitlines()]
            check_trial(rows, expected)
            runs[split].append(rows)
        for item, trials in zip(expected, zip(*runs[split], strict=True), strict=True):
            targets = [v["target"] for r in trials for v in r["results"].values()
                       if v["target"] is not None]
            if "fixed_target" in item:
                targets.append(item["fixed_target"])
            if any(q != targets[0] for q in targets):
                raise ValueError("Different endpoints")
    return runs, files, seal


def stats(trials, method):
    runs = [[r["results"][method] for r in trial] for trial in trials]
    values = [v for run in runs for v in run]
    wins = [v for v in values if won(v)]
    return dict(verified=[sum(map(won, run)) for run in runs],
                status=dict(Counter(v["status"] for v in values)),
                stop=dict(Counter(v["stop"] for v in values)),
                mean_ms=float(np.mean([v["ms"] for v in values])),
                mean_checks=float(np.mean([v["checks"] for v in values])),
                improved=sum(v.get("improvements", 0) > 0 for v in wins),
                max_error_mm=max((v["audit"]["error_mm"] for v in wins), default=None))


def spread(x, tol=1e-6):
    return dict(median=float(np.median(x)), lower=int(sum(x < -tol)),
                tied=int(sum(abs(x) <= tol)), higher=int(sum(x > tol)))


def contrast(trials, ref, alt, rng):
    result = paired(trials, ref, alt, rng)
    diffs = []
    for repeats in zip(*trials, strict=True):
        pairs = [(r["results"][ref], r["results"][alt]) for r in repeats]
        if all(won(a) and won(b) for a, b in pairs):
            diffs.append(np.mean([[b["audit"][k]-a["audit"][k] for k in ("commands", "rotation_deg")]
                                  for a, b in pairs], axis=0))
    if diffs:
        delta = np.asarray(diffs)
        for i, k in enumerate(("commands", "rotation_deg")):
            result[k].update(spread(delta[:, i]))
        # Sensitivity of a mean to rare large detours. Keep all observations
        # in the primary analysis and report symmetric 10% trimming separately.
        cut = len(diffs)//10
        result["trimmed_deg"] = float(np.mean(np.sort(delta[:, 1])[cut:len(diffs)-cut]))
    return result


def analyze(runs, seal):
    rng = np.random.default_rng(1850)
    summary = dict(seal=seal, draws=DRAWS, rng_seed=1850)
    for split, trials in runs.items():
        summary[split] = {}
        for group in SIZES:
            entries = {}
            for name in ("all", *ROBOTS):
                cohort = [[r for r in t if r["group"] == group and (name == "all" or r["robot"] == name)]
                          for t in trials]
                comparisons = COMPARISONS if name == "all" else COMPARISONS[:1]
                entries[name] = dict(count=len(cohort[0]), methods={m: stats(cohort, m) for m in NAMES},
                                     pairs=[contrast(cohort, a, b, rng) for a, b in comparisons])
            summary[split][group] = entries
    return summary


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--frozen", type=Path, default=DATA/"frozen")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.input.is_file():
        with ZipFile(args.input) as z:
            runs, files, seal = read_runs(z, args.frozen)
    else:
        runs, files, seal = read_runs(args.input, args.frozen)
    summary = analyze(runs, seal)
    args.output.mkdir(parents=True, exist_ok=False)
    write_json(args.output/"summary.json", summary)
    if args.input.is_dir():
        with ZipFile(args.output/"logs.zip", "x", compression=ZIP_DEFLATED) as z:
            for key, blob in files.items():
                z.writestr(key, blob)
