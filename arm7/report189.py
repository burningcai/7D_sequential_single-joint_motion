"""Rebuild paired and anytime statistics from the Phase 18.9 development logs."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .audit12 import fingerprint, records, write_json
from .boxes187 import travel
from .phase189 import (BUDGET, METHODS, REPEATS, SOURCE, TIMES, WORKERS, NativeArc,
                       native_model, placed, validate)
from .report18 import DRAWS, paired, won

DATA = Path("examples/phase189")


def check_query(item, method, result, times):
    if method != result["method"] or won(result) != ("path" in result):
        raise ValueError("Method or path mismatch")
    target = result["target"]
    start = item["scene"]["angles"]
    if won(result):
        if (not 0 <= result["first_ms"] <= times[-1] or result["audit"]["status"] != "pass"
                or not 0 <= result["audit"]["error_mm"] <= 1.
                or len(result["path"]) != result["audit"]["commands"]
                or not isclose(travel(start, result["path"]), result["audit"]["rotation_deg"],
                               abs_tol=1e-7)):
            raise ValueError("Invalid solution or timing")
    if method == "multi":
        return
    first = result["first"]
    if (first is not None) != won(result) or (first and first["ms"] != result["first_ms"]):
        raise ValueError("Inconsistent first solution")
    if set(result["checkpoints"]) != set(map(str, times)):
        raise ValueError("Missing checkpoint")
    previous = None
    for t, e in [(times[-1], first)]+[(t, result["checkpoints"][str(t)]) for t in times]:
        if e is None:
            if first and t >= first["ms"]:
                raise ValueError("Lost incumbent")
            continue
        n, cost, low = e["commands"], e["upper_deg"], e["lower_deg"]
        d = sum(abs(x-y) > 1e-10 for x, y in zip(start, target, strict=True))
        a = e["audit"]
        if (not first or not first["ms"] <= e["ms"] <= t or a["status"] != "pass"
                or not 0 <= a["error_mm"] <= 1. or not 0 <= e["min_extra"] <= e["extra"] <= 2
                or n != e["extra"]+d or n != a["commands"] or n != len(e["path"])
                or not isclose(travel(start, e["path"]), cost, abs_tol=1e-7)
                or not isclose(cost, a["rotation_deg"], abs_tol=1e-7)):
            raise ValueError("Invalid checkpoint")
        if e["extra"] == e["min_extra"]:
            if low is None or not 0 <= low <= cost or not isclose(cost-low, e["gap_deg"], abs_tol=1e-8):
                raise ValueError("Inconsistent angular bounds")
        elif low is not None or e["gap_deg"] is not None:
            raise ValueError("Unproved command count")
        if previous:
            if (e["ms"] < previous["ms"] or e["min_extra"] < previous["min_extra"]
                    or (n, cost) > (previous["commands"], previous["upper_deg"])):
                raise ValueError("Nonmonotone planning trace")
            old = previous["lower_deg"]
            if old is not None and (low is None or low < old-1e-7):
                raise ValueError("Lost a cost bound")
        previous = e
    if first and (previous["path"] != result["path"] or previous["audit"] != result["audit"]):
        raise ValueError("Final path mismatch")


def read_runs(folder):
    blobs = {}

    def read(key):
        data = folder.read(key) if isinstance(folder, ZipFile) else (folder/key).read_bytes()
        blobs[key] = data.replace(b"\r\n", b"\n")
        return blobs[key]

    cfg = json.loads(read("config.json"))
    if (cfg["source"] != fingerprint(SOURCE) or cfg["ms"] != BUDGET
            or cfg["times"] != list(TIMES) or cfg["methods"] != list(METHODS)
            or cfg["workers"] != WORKERS):
        raise ValueError("Wrong experiment configuration")
    items = records(SOURCE)
    runs = []
    for name in [f"r{i}" for i in REPEATS]+["curve"]:
        key = name+".jsonl"
        blob = read(key)
        if hashlib.sha256(blob).hexdigest() != cfg["logs"][key]:
            raise ValueError("Corrupted log")
        rows = [json.loads(line) for line in blob.splitlines()]
        methods = ("anytime",) if name == "curve" else METHODS
        for item, row in zip(items, rows, strict=True):
            if (any(row[k] != item[k] for k in ("seed", "robot", "group"))
                    or set(row["results"]) != set(methods)):
                raise ValueError("Unpaired log")
            for m, r in row["results"].items():
                check_query(item, m, r, TIMES if name == "curve" else (BUDGET,))
        runs.append(rows)
    for item, group in zip(items, zip(*runs, strict=True), strict=True):
        goals = [r["target"] for e in group for r in e["results"].values() if r["target"] is not None]
        if any(g != goals[0] or g != item.get("fixed_target", g) for g in goals):
            raise ValueError("Changed endpoint")
    return runs[:-1], runs[-1], blobs


def curve_stats(rows):
    data = [r["results"]["anytime"] for r in rows]
    output = {}
    for t in TIMES:
        available = [r["checkpoints"][str(t)] for r in data if r["checkpoints"][str(t)]]
        gaps = [e["gap_deg"] for e in available if e["gap_deg"] is not None]
        output[str(t)] = dict(verified=len(available), count_proven=len(gaps),
                              bounded=sum(g <= .5000000001 for g in gaps),
                              extra=dict(Counter(str(e["extra"]) for e in available)))
    initial = [r["checkpoints"][str(BUDGET)] for r in data]
    final = [r["checkpoints"][str(TIMES[-1])] for r in data]
    common = [(a, b) for a, b in zip(initial, final) if a]
    savings = [a["upper_deg"]-b["upper_deg"] for a, b in common if a["commands"] == b["commands"]]
    return dict(times=output, shared=len(common), fewer_commands=len(common)-len(savings),
                same_count=len(savings), improved_rotation=sum(s > 1e-7 for s in savings),
                mean_saved_deg=float(np.mean(savings)) if savings else None,
                additional=[r["seed"] for r, a, b in zip(rows, initial, final) if b and not a],
                fewer_seeds=[r["seed"] for r, a, b in zip(rows, initial, final)
                             if a and b["commands"] < a["commands"]])


def analyze(trials, curve):
    rng = np.random.default_rng(1890)
    summary = {}
    for label in ("all", "position", "blocked"):
        group = [[r for r in rows if label == "all" or r["group"] == label] for rows in trials]
        methods = {}
        for m in METHODS:
            runs = [[r["results"][m] for r in trial] for trial in group]
            all_runs = [e for run in runs for e in run]
            first = [e["first_ms"] for e in all_runs if won(e)]
            ms = [e["ms"] for e in all_runs]
            methods[m] = dict(verified=[sum(map(won, run)) for run in runs],
                              mean_ms=float(np.mean(ms)), max_ms=max(ms),
                              mean_checks=float(np.mean([r["checks"] for r in all_runs])),
                              median_first_ms=float(np.median(first)), p95_first_ms=float(np.percentile(first, 95)),
                              failures=dict(Counter(e["status"] for e in all_runs if not won(e))))
        comparisons = {m: paired(group, m, "anytime", rng) for m in ("multi", "serial")}
        summary[label] = dict(n=len(group[0]), methods=methods, comparisons=comparisons)
    return dict(input_sha256=fingerprint(SOURCE), deadline_ms=BUDGET, draws=DRAWS, groups=summary,
                curve=curve_stats(curve))


def replay_curve(rows):
    """Check each distinct saved checkpoint on two separate MuJoCo models."""
    total = 0
    for item, row in zip(records(SOURCE), rows, strict=True):
        r = row["results"]["anytime"]
        if not won(r):
            continue
        arc = NativeArc(placed(item["robot"], item["scene"], item.get("fixed_target")))
        model = native_model(item["robot"], item["scene"])
        saved = [r["first"], *r["checkpoints"].values()]
        paths = {tuple(map(tuple, e["path"])) for e in saved if e}
        for path in paths:
            validate(item, "anytime", arc, model, dict(target=r["target"]), path)
            total += 1
    return total


def export(folder, output):
    if folder.is_file():
        with ZipFile(folder) as archive:
            trials, curve, blobs = read_runs(archive)
    else:
        trials, curve, blobs = read_runs(folder)
    result = analyze(trials, curve)
    output.mkdir(parents=True, exist_ok=False)
    with ZipFile(output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for key, data in blobs.items():
            z.writestr(key, data)
    write_json(output/"summary.json", result)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA/"logs.zip")
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path, help="New report directory")
    mode.add_argument("--replay", action="store_true")
    args = p.parse_args()
    if args.output:
        export(args.input, args.output)
    else:
        with ZipFile(args.input) as z:
            trials, curve, _ = read_runs(z)
        print("Verified distinct curve paths:", replay_curve(curve))
