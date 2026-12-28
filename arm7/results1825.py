"""Audit the supplementary paired study and reproduce all headline metrics."""
import argparse
from collections import Counter
from functools import cache
import json
from math import isfinite
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, records, write_json
from .cover1825 import MAX_BOXES, TYPES
from .finite1824 import Status, bounds, parameterize
from .phase1825 import ROBOTS, ROOT, REPEATS, signature
from .report18 import bootstrap
from .report1825 import COUNTERS, read, validate
from .study1825 import OUT, VARIANTS, SNAPSHOTS, config, schedule
from .wordbb1825 import strings


@cache
def sizes(n, k):
    return {s: len(items) for s, items in strings(n, k).items()}


def verify_bb(result, n):
    stages, path = result["stages"], result["path"]
    if not 1 <= len(stages) <= 4 or len(stages) < 4 and not path:
        raise ValueError("Incomplete B&B layers")
    prev = dict.fromkeys((*COUNTERS, "ms"), 0)
    for k, stage in enumerate(stages, 1):
        if any(not isfinite(stage[h]) or stage[h] < prev[h] for h in (*COUNTERS, "ms")):
            raise ValueError("Bad cumulative counters")
        prev = stage
        found = bool(path) and k == len(stages)
        parts = stage["parts"]
        shapes = TYPES[k-1]
        if not parts or tuple(parts) != (shapes[:len(parts)] if found else shapes):
            raise ValueError("Missing B&B shape")
        remaining, weight = MAX_BOXES, n*(n-1)**(k-1)
        for s, p in parts.items():
            hit = found and s == next(reversed(parts))
            if (any(type(x) is not int or x < 0 for x in p.values())
                    or p["roots"] != sizes(n, k)[s]
                    or p["visited"] > remaining*p["roots"]//weight
                    or p["cells"] > (3000 if k < 4 else 192)
                    or p["collision"]+hit > p["cells"]
                    or p["cells"]+p["rejected"] > p["visited"]
                    or p["visited"] > p["roots"]+2*p["split"]
                    or p["roots"]+p["split"] != p["rejected"]+p["collision"]+p["open"]+hit):
                raise ValueError("Bad B&B root or budget accounting")
            weight -= p["roots"]
            remaining -= p["visited"]
        status = "VERIFIED" if found else "UNKNOWN" if any(p["open"] for p in parts.values()) else "EXCLUDED"
        if stage["status"] != status:
            raise ValueError("Unjustified B&B status")
    if path:
        counts, _ = parameterize(n, path)
        shape = "+".join(map(str, sorted(filter(bool, counts), reverse=True)))
        if len(path) != len(stages) or shape != next(reversed(parts)):
            raise ValueError("Unexpected B&B witness")
    if (result["lower"], result["upper"]) != snapshot(result, float("inf")):
        raise ValueError("Inconsistent B&B bounds")


def snapshot(result, ms):
    stages = {k: Status[s["status"]] for k, s in enumerate(result["stages"], 1) if s["ms"] <= ms}
    lb, ub = bounds(stages, at_goal=False)
    return lb, ub if isfinite(ub) else None


def check(row, old, n):
    if (row["seed"] != old["seed"] or row["robot"] != old["robot"]
            or len(row["runs"]) != REPEATS or row["geometric"] not in (1, 2, 3)):
        raise ValueError("Wrong input or repeat count")
    current = row["runs"][0]
    previous = old["runs"][0]["memo"]
    if signature(current["full"]) != signature(previous) or current["full"]["path"] != previous["path"]:
        raise ValueError("Reference search changed")
    paths = set()
    for r, run in enumerate(row["runs"]):
        if tuple(run) != schedule(row["seed"], r):
            raise ValueError("Incorrect run order")
        for m, v in run.items():
            (verify_bb if m == "generic_bb" else validate)(v, n)
            if (signature(v) != signature(current[m]) or v["path"] != current[m]["path"]
                    or any(a[h] != b[h] for a, b in zip(v["stages"], current[m]["stages"], strict=True)
                           for h in COUNTERS)):
                raise ValueError("Unstable work trace")
            for s in v["stages"]:
                for shape, part in s["parts"].items():
                    if m == "no_box_collision" and part.get("collision"):
                        raise ValueError("Collision cut retained")
                    if m == "no_repeat" and "2" in shape and not part.get("stopped"):
                        if part["roots"] != part["open"] or part["roots"] != part["skipped"] or part["cells"]:
                            raise ValueError("Skipped root lost")
            if v["path"]:
                paths.add(json.dumps(v["path"]))
    if (len(paths) != len(row["audits"]) or paths != {json.dumps(v["path"]) for v in row["audits"]}
            or any(v["status"] != "pass" or not 0 <= v["error_mm"] <= 1 for v in row["audits"])):
        raise ValueError("Missing replay")
    best = min((v["upper"] for v in current.values() if v["upper"]), default=np.inf)
    if max([row["geometric"]]+[v["lower"] for v in current.values()]) > best:
        raise ValueError("Contradictory bounds")


def load(root=OUT):
    hashes = json.loads((root/"hashes.json").read_bytes())
    if (set(hashes) != {"settings.json", "trials.jsonl", "smoke.jsonl"}
            or any(fingerprint(root/k) != v for k, v in hashes.items())
            or config() != json.loads((root/"settings.json").read_bytes())):
        raise ValueError("Experiment fingerprint mismatch")
    rows = records(root/"trials.jsonl")
    for row, old, scene in zip(rows, read(ROOT), records(ROOT/"scenes.jsonl"), strict=True):
        check(row, old, len(scene["scene"]["angles"]))
        row["common"] = old["runs"][0]["memo"]["upper"]
    return rows


def metrics(rows, name):
    trials = [[r[name] for r in row["runs"]] for row in rows]
    data = [t[0] for t in trials]
    stages = [s for v in data for s in v["stages"]]
    parts = [p for s in stages for p in s["parts"].values()]
    time = np.array([np.median([v["stages"][-1]["ms"] for v in t]) for t in trials])
    fixed = [v["lower"] == row["common"] for v, row in zip(data, rows)]
    own = [v["lower"] == v["upper"] for v in data]
    clock = {}
    for ms in SNAPSHOTS:
        cuts = [(snapshot(r[name], ms), row["common"]) for row in rows for r in row["runs"]]
        clock[str(ms)] = dict(fixed=sum(lo == common for (lo, hi), common in cuts),
                              own=sum(lo == hi for (lo, hi), common in cuts))
    out = dict(fixed=sum(fixed), own=sum(own), witnesses=sum(bool(v["path"]) for v in data),
               combined=sum(max(v["lower"], row["geometric"]) == row["common"]
                            for v, row in zip(data, rows)),
               lower=dict(Counter(str(v["lower"]) for v in data)),
               upper=dict(Counter(str(v["upper"]) for v in data)),
               unresolved_layers=sum(s["status"] == "UNKNOWN" for s in stages),
               mean_ms=float(time.mean()), median_ms=float(np.median(time)),
               p95_ms=float(np.percentile(time, 95)), snapshots=clock,
               **{h: sum(v["stages"][-1][h] for v in data) for h in COUNTERS},
               **{h: sum(p.get(h, 0) for p in parts) for h in
                  ("visited", "cells", "collision", "open", "skipped", "stopped")})
    return out, np.column_stack((np.array(fixed)*100, np.array(own)*100, time))


def describe(rows):
    names = [row["robot"] for row in rows]
    rng = np.random.default_rng(18250)
    stats, arrays, pairs = {}, {}, {}
    for m in VARIANTS:
        stats[m], arrays[m] = metrics(rows, m)
    for m in ("generic_bb", *VARIANTS[1:-1]):
        delta = arrays["full"]-arrays[m]
        ci = bootstrap(delta, names, rng)
        pairs[m] = {label: dict(mean=float(delta[:, i].mean()), ci95=ci[i],
                                full_higher=int((delta[:, i] > 0).sum()),
                                other_higher=int((delta[:, i] < 0).sum()))
                    for i, label in enumerate(("fixed_pp", "own_pp", "ms"))}
    repeated, replaced, lost = [], [], []
    for row in rows:
        ref = row["runs"][0]["full"]["path"]
        if len(set(j for j, _ in ref)) < len(ref):
            repeated.append(row["seed"])
            alt = row["runs"][0]["no_repeat"]["path"]
            (replaced if alt and len(alt) == len(ref) else lost).append(row["seed"])
    return dict(n=len(rows), known=sum(bool(r["common"]) for r in rows),
                geometric_only=sum(r["geometric"] == r["common"] for r in rows),
                geometric=dict(Counter(str(r["geometric"]) for r in rows)),
                distinct_replays=sum(len(r["audits"]) for r in rows),
                repeated=repeated, replaced=replaced, lost=lost, methods=stats, full_minus=pairs)


def summary(root=OUT):
    rows = load(root)
    return dict(overall=describe(rows), robots={robot: describe([r for r in rows if r["robot"] == robot])
                                               for robot in ROBOTS})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    p.add_argument("--output", type=Path)
    args = p.parse_args()
    data = summary(args.input)
    if args.output:
        if args.output.exists():
            p.error("Use a new file")
        write_json(args.output, data)
    print(json.dumps(data["overall"], indent=2))
