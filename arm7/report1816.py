"""Audit paired runs, archive logs, and estimate paired effects by development scene."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .audit12 import write_json
from .optimize185 import cost, waypoints
from .phase1816 import METHODS, SCHEDULE, cases, signature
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
        if not won(r):
            if (r["first_ms"] is not None or r["best_ms"] is not None
                    or any(k in r for k in ("path", "audit", "raw"))):
                raise ValueError("Inconsistent failure")
            continue
        a = r["audit"]
        if (not 0 <= r["first_ms"] <= r["best_ms"] <= min(ms, r["ms"])
                or a["status"] != "pass" or not 0 <= a["error_mm"] <= 1
                or not 1 <= len(r["path"]) == a["commands"] <= 32):
            raise ValueError("Late or unverified path")
        paths = [(r["path"], a["rotation_deg"])]
        if method == "mann":
            paths.append((r["raw"], r["raw_deg"]))
            if len(r["raw"]) < len(r["path"]) or r["raw_deg"]+1e-8 < a["rotation_deg"]:
                raise ValueError("Realignment increased cost")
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


def stats(trials, rng):
    out = dict(n=len(trials[0]), repeats=len(trials), methods={}, contrasts={})
    all_rows = [r for batch in trials for r in batch]
    common = [block for block in zip(*trials, strict=True)
              if all(won(v) for r in block for v in r["results"].values())]
    out["common_all"] = len(common)
    for m in METHODS:
        flat = [r["results"][m] for r in all_rows]
        passed = [r for r in flat if won(r)]
        joint = [r["results"][m] for block in common for r in block]
        entry = dict(verified=[sum(won(r["results"][m]) for r in batch) for batch in trials],
                     robots={name: [sum(won(r["results"][m]) for r in batch if r["robot"] == name)
                                    for batch in trials] for name in ROBOTS},
                     mean_ms=float(np.mean([v["ms"] for v in flat])),
                     mean_checks=float(np.mean([v["checks"] for v in flat])),
                     late=sum(r["results"][m]["ms"] > r["budget"] for r in all_rows),
                     max_ms=max(v["ms"] for v in flat),
                     failed=dict(Counter(v["stop"] for v in flat if not won(v))))
        if passed:
            entry["first_p95_ms"] = float(np.percentile([v["first_ms"] for v in passed], 95))
        if joint:
            entry["common"] = {
                k: float(np.mean([v["audit"][k] for v in joint]))
                for k in ("commands", "rotation_deg")}
            entry["common"]["first_ms"] = float(np.mean([v["first_ms"] for v in joint]))
        if m == "mann" and passed:
            saved = [len(v["raw"])-len(v["path"]) for v in passed]
            entry["alignment"] = dict(n=len(saved), reduced=sum(x > 0 for x in saved),
                                      before=float(np.mean([len(v["raw"]) for v in passed])),
                                      after=float(np.mean([len(v["path"]) for v in passed])),
                                      mean_saved_deg=float(np.mean([v["raw_deg"]-v["audit"]["rotation_deg"]
                                                                    for v in passed])),
                                      over_limit=sum(len(v["raw"]) > 32 for v in passed),
                                      child_queries=sum(v["children"] > 0 for v in flat))
        out["methods"][m] = entry
    for ref in ("mann", "rrt_opt"):
        contrast = paired(trials, ref, "anytime", rng)
        both = [(r["results"][ref], r["results"]["anytime"]) for r in all_rows
                if won(r["results"][ref]) and won(r["results"]["anytime"])]
        contrast["commands_by_query"] = dict(
            fewer=sum(len(b["path"]) < len(a["path"]) for a, b in both),
            equal=sum(len(b["path"]) == len(a["path"]) for a, b in both),
            more=sum(len(b["path"]) > len(a["path"]) for a, b in both))
        # Condition on equal command counts for each pair in every repetition.
        same, names = [], []
        for block in zip(*trials, strict=True):
            pairs = [(r["results"][ref], r["results"]["anytime"]) for r in block]
            if all(won(a) and won(b) and len(a["path"]) == len(b["path"]) for a, b in pairs):
                names.append(block[0]["robot"])
                same.append(np.mean([[a["audit"]["rotation_deg"], b["audit"]["rotation_deg"]]
                                     for a, b in pairs], axis=0))
        if same:
            a, b = np.array(same).T
            diff = b-a
            contrast["same_commands"] = dict(n=len(same), ref=float(a.mean()), alt=float(b.mean()),
                delta=float(diff.mean()), ci95=bootstrap(diff[:, None], names, rng)[0],
                less=int((diff < -1e-6).sum()), more=int((diff > 1e-6).sum()))
        out["contrasts"][ref] = contrast
    return out


def analyze(runs):
    rng = np.random.default_rng(1816)
    report = {str(ms): stats(runs[ms], rng) for ms in sorted(runs)}
    for key in ("original", "fresh"):
        report["200_"+key] = stats([[r for r in batch if r["group"] == key]
                                    for batch in runs[200]], rng)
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
