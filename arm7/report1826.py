"""Reconcile layer accounting, witness provenance and scaling measurements."""
import argparse
from collections import Counter
import json
from math import comb, isfinite
from pathlib import Path
from statistics import median

import numpy as np

from .audit12 import fingerprint, records, write_json
from .finite1824 import Status, bounds, parameterize
from .phase1824 import layer_size
from .phase1826 import (CAP, MAX_BOXES, PREVIEW, PROBE_LIMIT, ROOT, TYPES,
                        inputs, settings)


def check_part(p, roots, hit, cap):
    if (any(type(p[key]) is not int or p[key] < 0 for key in
            ("cells", "split", "roots", "position", "collision", "open"))
            or p["roots"] != roots or p["cells"] > cap
            or p["cells"] != p["position"]+p["collision"]+p["split"]+hit
            or p["cells"]+p["open"] != roots+2*p["split"]):
        raise ValueError("Incomplete local partition")
    if (not 0 <= p.get("guided", 0) <= p["split"]
            or not 0 <= p.get("probes", 0) <= PROBE_LIMIT
            or p.get("boundary_hit") and not (hit and p["probes"])):
        raise ValueError("Invalid refinement counters")


def check_result(result, n, path):
    stages = result["stages"]
    if not 1 <= len(stages) <= 4 or (len(stages) < 4 and not path):
        raise ValueError("Incomplete layers")
    winning = None
    if path:
        if len(path) != len(stages):
            raise ValueError("Wrong witness depth")
        counts, _ = parameterize(n, path)
        winning = "+".join(map(str, sorted(filter(bool, counts), reverse=True)))
    roots, layers = {}, {}
    prev = dict.fromkeys(("ms", "sweeps", "checks", "nodes", "queries", "unknown_arcs"), 0)
    for k, s in enumerate(stages, 1):
        if any(not isfinite(s[key]) or s[key] < prev[key] for key in prev):
            raise ValueError("Invalid cumulative counts")
        prev = {key: s[key] for key in prev}
        parts = s["parts"]
        win = winning if k == len(stages) else None
        types = TYPES[k-1]
        if win and win not in types:
            raise ValueError("Wrong multiplicity type")
        expected = types[:types.index(win)+1] if win else types
        if win and "preview" in parts.get(win, {}):
            expected = types
        if tuple(parts) != expected:
            raise ValueError("Incomplete layer types")
        closed = True
        for name, p in parts.items():
            d = len(name.split("+"))
            if not 0 <= p["rejected"] <= p["visited"] <= MAX_BOXES:
                raise ValueError("Invalid position counts")
            if d not in roots:
                if p.get("stopped"):
                    roots[d] = None
                else:
                    roots[d] = p["roots"]
                    if 2*(roots[d]+p["rejected"]) != p["visited"]+comb(n, d):
                        raise ValueError("Unaccounted position leaves")
            elif p["visited"] or p["rejected"]:
                raise ValueError("Duplicate support cover")
            if p.get("stopped") or roots[d] is None:
                if not p.get("stopped") or roots[d] is not None or win == name:
                    raise ValueError("Stopped cover used")
                closed = False
                continue
            expected_roots = roots[d]*comb(d, name.count("2"))
            if "preview" in p:
                if name != "2+1+1" or not p["preview"]["open"]:
                    raise ValueError("Invalid restart")
                check_part(p["preview"], expected_roots, False, PREVIEW)
            check_part(p, expected_roots, win == name, CAP)
            closed &= not p["open"]
        layers[k] = Status.VERIFIED if win else Status.EXCLUDED if closed else Status.UNKNOWN
        if s["status"] != layers[k].name:
            raise ValueError("Unsupported layer conclusion")
    lo, hi = bounds(layers, at_goal=False)
    if (lo, hi if path else None) != (result["lower"], result["upper"]):
        raise ValueError("Unsupported search interval")


def validate(rows, scale):
    selected, fifth = {}, {}
    for r, (item, cohort, old) in zip(rows, inputs(), strict=True):
        if (r["seed"], r["robot"], r["cohort"]) != (item["seed"], item["robot"], cohort):
            raise ValueError("Mismatched scene")
        if (r["prior"]["path"] if r["prior"] else []) != old:
            raise ValueError("Changed historical witness")
        search = r["search"]
        check_result(search, len(item["scene"]["angles"]), r["fresh"]["path"] if r["fresh"] else ())
        witnesses = [v for v in (r["fresh"], r["prior"]) if v]
        if any(v["status"] != "pass" or not 0 <= v["error_mm"] <= 1 for v in witnesses):
            raise ValueError("Invalid replay")
        upper = min((len(v["path"]) for v in witnesses), default=None)
        if (r["lower"] != search["lower"] or upper != r["upper"]
                or upper is not None and r["lower"] > upper):
            raise ValueError("Inconsistent combined interval")
        if r["lower"] == 5:
            fifth[r["seed"]] = r
        if cohort == "cohort72" and len(search["stages"]) == 4:
            selected.setdefault(item["robot"], r)
    if [c["seed"] for c in scale["checks"]] != list(fifth):
        raise ValueError("Missing reference run")
    for record in scale["checks"]:
        seed = record["seed"]
        case = fifth[seed]
        old, fourth = record["reference"], record["fourth"]
        if (old["seed"] != seed or old["lower"] != 4 or old["upper"] is not None
                or fourth["seed"] != seed or "path" in fourth or tuple(fourth["parts"]) != TYPES[-1]
                or record["witness"] != case["prior"]):
            raise ValueError("Invalid reference check")
        for name, p in fourth["parts"].items():
            if p.get("stopped") or p["open"]:
                raise ValueError("Reference search not closed")
            check_part(p, case["search"]["stages"][-1]["parts"][name]["roots"], False, CAP)
    for rec, case in zip(scale["native"], selected.values(), strict=True):
        if rec["seed"] != case["seed"] or rec["robot"] != case["robot"] or len(rec["stages"]) != 4:
            raise ValueError("Memory cohort mismatch")
        for k, s in enumerate(rec["stages"], 1):
            layers = {i+1: Status[v["status"]] for i, v in enumerate(case["search"]["stages"][:k])}
            low, high = bounds(layers, at_goal=False)
            if (s["peak_bytes"] <= 0 or s["k"] != k or s["lower"] != low
                    or s["upper"] != (high if isfinite(high) else None)):
                raise ValueError("Memory run disagrees")
    for g, (n, k) in zip(scale["graph"], ((n, k) for n in (6, 7) for k in range(1, 9)), strict=True):
        if ((g["n"], g["k"]) != (n, k) or not 0 < g["calls"] <= g["edges"]
                or g["peak_bytes"] <= 0 or len(g["times_ms"]) != 3
                or median(g["times_ms"]) != g["median_ms"]
                or any(g[key] != val for key, val in layer_size(n, k)["total"].items())):
            raise ValueError("Invalid discrete scaling")


def describe(rows):
    fourth = [r for r in rows if len(r["search"]["stages"]) == 4]
    depths = []
    for k in range(1, 5):
        subset = [r["search"]["stages"][:k] for r in fourth]
        ms = [stages[-1]["ms"] for stages in subset]
        def total(stages, field):
            return sum(p.get(field, 0)+p.get("preview", {}).get(field, 0)
                       for s in stages for p in s["parts"].values())
        depths.append(dict(k=k, n=len(subset), median_ms=median(ms), p95_ms=float(np.percentile(ms, 95)),
                           median_sweeps=median(s[-1]["sweeps"] for s in subset),
                           median_positions=median(total(s, "visited") for s in subset),
                           median_cells=median(total(s, "cells") for s in subset)))
    return dict(n=len(rows), depths=depths, fresh=sum(bool(r["fresh"]) for r in rows),
                prior=sum(bool(r["prior"]) for r in rows),
                intervals=dict(Counter(f"{r['lower']},{r['upper']}" for r in rows)),
                boundary_hits=[r["seed"] for r in rows if any(
                    p.get("boundary_hit") for s in r["search"]["stages"] for p in s["parts"].values())])


def summary(root=ROOT):
    hashes = json.loads((root/"hashes.json").read_bytes())
    if (set(hashes) != {"settings.json", "cases.jsonl"}
            or any(fingerprint(root/name) != h for name, h in hashes.items())
            or settings() != json.loads((root/"settings.json").read_bytes())):
        raise ValueError("Broken configuration or run hash")
    rows = records(root/"cases.jsonl")
    scale = json.loads((root/"scaling.json").read_bytes())
    validate(rows, scale)
    five = []
    for row in rows:
        if row["lower"] != 5:
            continue
        stage = row["search"]["stages"][-1]
        five.append(dict(seed=row["seed"], robot=row["robot"], error_mm=row["prior"]["error_mm"],
                         path=row["prior"]["path"], ms=stage["ms"], parts=stage["parts"]))
    return dict(cohorts={name: describe([r for r in rows if r["cohort"] == name])
                         for name in ("cohort72", "gap17")}, five=five,
                scaling_hash=fingerprint(root/"scaling.json"))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = summary(args.input)
    if args.output:
        if args.output.exists():
            parser.error("Use a new output")
        write_json(args.output, result)
    print(json.dumps(result["cohorts"], indent=2))
    print("Five-command cases:", [r["seed"] for r in result["five"]])
