"""Challenge the multi-geometry checker with saved Phase 17 paths."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
import math
from pathlib import Path

import numpy as np

from .audit12 import freeze, records, write_json
from .controller import Collision
from .native_arc175 import NativeArc
from .sets17 import DATA
from .sets175 import placed


def check_path(arc, commands):
    q = arc.arm.data.qpos.copy()
    for i, (joint, angle) in enumerate(commands, 1):
        result = arc.check(q, joint, angle)
        if not result.free:
            return dict(status=result.status, command=i, angle=result.angle, pair=result.pair)
        q[joint-1] = math.radians(angle)
    return dict(status="free", endpoint=np.rad2deg(q).tolist())


def test_paths(item):
    out = dict(seed=item["seed"], robot=item["robot"], paths=[])
    try:
        arc = NativeArc(placed(item["robot"], item["scene"]))
    except Collision:
        arc = None
    for source, method, status, result in item["paths"]:
        if arc is None:
            check = dict(status="start")
        else:
            check = check_path(arc, result["path"])
        out["paths"].append(dict(source=source, method=method, reference=status, check=check))
    return out


def inputs():
    cases = {r["seed"]: dict(r, paths=[]) for r in records(DATA/"dev.jsonl")}
    old = {r["seed"]: r["results"] for r in records(DATA/"episodes.jsonl")}
    for row in records(DATA/"replay.jsonl"):
        case = cases[row["seed"]]
        for k, audit in row["results"].items():
            case["paths"].append(("proxy", k, audit["status"], old[row["seed"]][k]))
    for row in records(DATA/"native_episodes.jsonl"):
        for k, result in row["results"].items():
            if "audit" in result:
                cases[row["seed"]]["paths"].append(("sampled", k, result["audit"]["status"], result))
    return [r for r in cases.values() if r["paths"]]


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = list(pool.map(test_paths, inputs()))
    freeze(args.output/"challenge.jsonl", rows)
    counts = {}
    for r in rows:
        for record in r["paths"]:
            key = record["source"]+"/"+record["reference"]
            counts.setdefault(key, Counter())[record["check"]["status"]] += 1
    print(counts)
    write_json(args.output/"challenge.json", counts)
    if any(c["free"] for k, c in counts.items() if not k.endswith("/pass")):
        raise AssertionError("Accepted a path with a known contact")


if __name__ == "__main__":
    main()
