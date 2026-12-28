"""Validate paired traces and reconstruct the Phase 18.25 comparison."""
import argparse
from collections import Counter
import json
from math import comb, isfinite
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, records, write_json
from .cover1825 import TYPES, MAX_BOXES
from .finite1824 import Status, bounds, parameterize
from .phase1825 import (ROOT, ROBOTS, BASE, N, METHODS, REPEATS, BUDGET_MS,
                        order, settings, signature)
from .report18 import bootstrap

COUNTERS = ("sweeps", "checks", "queries", "nodes", "uncertain")


def validate(result, n):
    stages = result["stages"]
    path = result["path"]
    if not 1 <= len(stages) <= 4 or len(stages) < 4 and not path:
        raise ValueError("Missing command layer")
    layers = {}
    roots = {}
    prev = dict.fromkeys((*COUNTERS, "ms"), 0)
    for k, stage in enumerate(stages, 1):
        if any(not isfinite(stage[h]) or stage[h] < prev[h] for h in (*COUNTERS, "ms")):
            raise ValueError("Invalid cumulative measurement")
        prev = stage
        if not 0 <= stage["sweeps"] <= stage["nodes"] <= stage["checks"]:
            raise ValueError("Invalid sweep counters")
        closed = True
        found = bool(path) and k == len(stages)
        parts = stage["parts"]
        expected = TYPES[k-1]
        if not parts or tuple(parts) != (expected[:len(parts)] if found else expected):
            raise ValueError("Missing multiplicity type")
        for shape, p in parts.items():
            d = len(shape.split("+"))
            if not 0 <= p["visited"] <= MAX_BOXES or not 0 <= p["rejected"] <= p["visited"]:
                raise ValueError("Invalid cover count")
            if d not in roots:
                if p.get("stopped"):
                    roots[d] = None
                else:
                    roots[d] = p["roots"]
                    if 2*(roots[d]+p["rejected"]) != p["visited"]+comb(n, d):
                        raise ValueError("Incomplete position tree")
            elif p["visited"] or p["rejected"]:
                raise ValueError("Unexpected repeated cover")
            if p.get("stopped") or roots[d] is None:
                if not p.get("stopped") or roots[d] is not None:
                    raise ValueError("Inconsistent cover status")
                closed = False
                continue
            if any(type(x) is not int or x < 0 for x in p.values()):
                raise ValueError("Invalid box count")
            hit = found and shape == next(reversed(parts))
            if (p["roots"] != roots[d]*comb(d, shape.count("2"))
                    or p["cells"] > (192 if k == 4 else 3000)
                    or p["roots"]+2*p["split"] != p["cells"]+p["open"]
                    or p["cells"] != p["position"]+p["collision"]+p["split"]+hit):
                raise ValueError("Incomplete local box accounting")
            closed &= not p["open"]
        layers[k] = Status.VERIFIED if found else Status.EXCLUDED if closed else Status.UNKNOWN
        if stage["status"] != layers[k].name:
            raise ValueError("Unjustified layer verdict")
    if path:
        counts, _ = parameterize(n, path)
        shape = "+".join(map(str, sorted(filter(bool, counts), reverse=True)))
        if len(path) != len(stages) or shape != next(reversed(parts)) or parts[shape].get("stopped"):
            raise ValueError("Witness in wrong layer")
    lo, hi = bounds(layers, at_goal=False)
    if (lo, hi if path else None) != (result["lower"], result["upper"]):
        raise ValueError("Unsupported interval")


def check_row(scene, row):
    if (row["seed"], row["robot"]) != (scene["seed"], scene["robot"]) or len(row["runs"]) != REPEATS:
        raise ValueError("Unpaired trial")
    n = len(scene["scene"]["angles"])
    paths = set()
    ref = None
    for i, run in enumerate(row["runs"]):
        if tuple(run) != order(row["seed"], i):
            raise ValueError("Method order changed")
        for m, result in run.items():
            validate(result, n)
            if ref is None:
                ref = signature(result)
            if signature(result) != ref:
                raise ValueError("Unmatched outcomes")
            first = row["runs"][0][m]
            if (first["path"] != result["path"] or
                    any(a[h] != b[h] for a, b in zip(first["stages"], result["stages"], strict=True)
                        for h in COUNTERS)):
                raise ValueError("Nondeterministic search")
            if result["path"]:
                paths.add(json.dumps(result["path"]))
    if (paths != {json.dumps(v["path"]) for v in row["audits"]} or len(paths) != len(row["audits"])
            or any(v["status"] != "pass" or not 0 <= v["error_mm"] <= 1 for v in row["audits"])):
        raise ValueError("Missing or invalid replay")


def read(root):
    hashes = json.loads((root/"hashes.json").read_bytes())
    if set(hashes) != {"trials.jsonl", "scenes.jsonl", "memory.jsonl", "settings.json"} or any(
            fingerprint(root/f) != h for f, h in hashes.items()):
        raise ValueError("Broken archive hash")
    if json.loads((root/"settings.json").read_bytes()) != settings():
        raise ValueError("Protocol or solver changed")
    rows = records(root/"trials.jsonl")
    scenes = records(root/"scenes.jsonl")
    if len(rows) != N*len(ROBOTS):
        raise ValueError("Wrong cohort size")
    for idx, (scene, row) in enumerate(zip(scenes, rows, strict=True)):
        if (scene["group"] != "position" or scene["robot"] != list(ROBOTS)[idx//N]
                or scene["seed"] != BASE+100000*(idx//N)+idx%N):
            raise ValueError("Different scene cohort")
        check_row(scene, row)
    return rows


def describe(rows):
    measurements, table = {}, {}
    results = [row["runs"][0]["memo"] for row in rows]
    for m in METHODS:
        trials = [[r[m] for r in row["runs"]] for row in rows]
        times = np.array([np.median([r["stages"][-1]["ms"] for r in runs]) for runs in trials])
        measurements[m] = times
        table[m] = dict(mean_ms=float(times.mean()), median_ms=float(np.median(times)),
                        p95_ms=float(np.percentile(times, 95)),
                        tight_200ms=sum(r["lower"] == r["upper"] and r["stages"][-1]["ms"] <= BUDGET_MS
                                        for runs in trials for r in runs),
                        **{h: sum(rs[0]["stages"][-1][h] for rs in trials) for h in COUNTERS})
    comparisons = {}
    rng = np.random.default_rng(1825)
    for alt, ref in (("graph", "memo"), ("lazy", "memo"), ("graph", "words")):
        diff = measurements[alt]-measurements[ref]
        ci = bootstrap(diff[:, None], [r["robot"] for r in rows], rng)[0]
        comparisons[alt+"_minus_"+ref] = dict(mean_ms=float(diff.mean()), ci95_ms=ci,
                                             faster=int((diff < 0).sum()))
    layers = {}
    for i in range(4):
        parts = [v["stages"][i] for v in results if len(v["stages"]) > i]
        layers[str(i+1)] = dict(status=dict(Counter(v["status"] for v in parts)),
                                **{key: sum(p.get(key, 0) for v in parts for p in v["parts"].values())
                                   for key in ("visited", "cells", "open", "collision", "stopped")})
    return dict(n=len(rows), distinct_replays=sum(len(row["audits"]) for row in rows),
                bounds=dict(Counter(f"{v['lower']},{v['upper'] or 'inf'}" for v in results)),
                layers=layers, methods=table, differences=comparisons)


def summary(root=ROOT):
    rows = read(root)
    memory = records(root/"memory.jsonl")
    if [r["seed"] for r in memory] != [22000022, 22100000, 22200000]:
        raise ValueError("Memory sample changed")
    return dict(overall=describe(rows),
                robots={name: describe([r for r in rows if r["robot"] == name]) for name in ROBOTS},
                dev_peak_mib={m: max(r["peak_bytes"][m] for r in memory)/2**20 for m in METHODS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    report = summary(args.input)
    if args.output:
        if args.output.exists():
            p.error("Choose a new summary path")
        write_json(args.output, report)
    print(json.dumps(report["overall"], indent=2))
