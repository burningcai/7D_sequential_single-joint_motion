"""Matched path quality after removing monotone subdivisions. Independent postprocessing."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit12 import DATA, Verifier, fingerprint, records, write_json
from .intervals import ArcChecker
from .phase13 import GROUPS


def coalesce(angles, path):
    out = []
    current = list(angles)
    previous = 0.
    for j, target in path:
        delta = target-current[j-1]
        if delta == 0:
            continue
        if out and out[-1][0] == j and previous*delta > 0:
            out.pop()
        out.append((j, target))
        previous = delta
        current[j-1] = target
    return out


def compare(root, group):
    source = DATA/(group+".jsonl")
    meta = json.loads((root/"metrics.json").read_text(encoding="utf8"))
    if meta["report"][group]["sha256"] != fingerprint(source):
        raise ValueError("Wrong scene set")
    layouts = {r["seed"]: r["scene"] for r in records(source)}
    rows = records(root/(group+".jsonl"))
    if len(rows) != len(layouts) or {r["seed"] for r in rows} != layouts.keys():
        raise ValueError("Incomplete result log")
    verifier = Verifier()
    checker = ArcChecker(verifier.scene, margin=meta["config"]["margin_mm"]/1000,
                         resolution=meta["config"]["resolution"])
    methods = ("rrt", "detour")
    values = {k: [] for k in methods}
    common = []
    for row in rows:
        pair = {r["method"]: r for r in row["results"]
                if r["mode"] == "interval" and r["status"] == "verified"}
        if not all(k in pair for k in methods):
            continue
        common.append(row["seed"])
        layout = layouts[row["seed"]]
        for k in methods:
            path = coalesce(layout["angles"], pair[k]["path"])
            audit = verifier.replay(layout, path, clearance=False)
            q = np.deg2rad(layout["angles"])
            for j, t in path:
                if not checker.can_execute_from(q, j, t):
                    raise ValueError(f"Uncertified merged arc at {row['seed']}")
                q[j-1] = np.deg2rad(t)
            if not audit["success"] or not np.isclose(
                    pair[k]["audit"]["rotation_deg"], audit["rotation_deg"], atol=1e-8, rtol=0.):
                raise ValueError(f"Invalid merge at {row['seed']}")
            values[k].append([len(pair[k]["path"]), len(path), audit["rotation_deg"]])
    keys = ("raw_commands", "merged_commands", "rotation_deg")
    return dict(common=common, count=len(common), means={
        k: dict(zip(keys, np.mean(v, axis=0).tolist())) if v else None for k, v in values.items()})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    result = {}
    for root in sorted(args.input.glob("planning*")):
        result[root.name] = {g: compare(root, g) for g in GROUPS}
        print(root.name, result[root.name]["hard"]["means"])
    if not result:
        p.error("Expected planning runs")
    write_json(args.output, result)


if __name__ == "__main__":
    main()
