"""Lock a protocol and generate disjoint native test scenes before evaluation."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .phase185 import BUDGET, METHODS, REPEATS, SOURCE, WORKERS
from .robots17 import ROBOTS
from .sets175 import generate

BASE = 26000000
SIZES = {"position": 128, "blocked": 64}
PLAN = Path("docs/phase185/protocol.md")


def protocol():
    modules = ("audit12 audit175 baselines compare13 controller ik intervals native17 native_arc175 "
               "optimize185 phase14 phase175 phase18 phase185 propagate15 report18 robots17 "
               "scene sets17 sets175 sets185 witness15 yield14").split()
    paths = [Path("arm7")/(name+".py") for name in modules]+[PLAN, Path("uv.lock")]
    paths.extend(sorted(p for p in Path("arm7/models17").rglob("*") if p.suffix in (".xml", ".stl", ".obj")))
    hashes = {p.as_posix():
              hashlib.sha256(p.read_bytes()).hexdigest() if p.suffix == ".stl" else fingerprint(p)
              for p in paths}
    return dict(base=BASE, counts=SIZES, methods=list(METHODS), repeats=list(REPEATS),
                ms=BUDGET, workers=WORKERS, robots=list(ROBOTS), source_hashes=hashes,
                development=fingerprint(SOURCE), mujoco=mj.__version__, numpy=np.__version__)


def check_rows(rows):
    if len(rows) != sum(SIZES.values())*len(ROBOTS):
        raise ValueError("Incorrect number of test cases")
    previous = records(SOURCE)
    seeds = {r["seed"] for r in previous}
    scenes = {json.dumps(r["scene"], sort_keys=True) for r in previous}
    for i, name in enumerate(ROBOTS):
        for k, (group, size) in enumerate(SIZES.items()):
            first = BASE+i*100000+k*50000
            cohort = [r for r in rows if r["robot"] == name and r["group"] == group]
            if len(cohort) != size:
                raise ValueError("Incomplete cohort")
            for offset, r in enumerate(cohort):
                seed = r["seed"]
                key = json.dumps(r["scene"], sort_keys=True)
                if (seed in seeds or key in scenes or not first <= seed < first+50000
                        or (group == "position" and seed != first+offset)
                        or (group == "blocked") != ("fixed_target" in r)):
                    raise ValueError("Unexpected or overlapping test case")
                seeds.add(seed)
                scenes.add(key)


def verify(root):
    locked = json.loads((root/"protocol.json").read_text(encoding="utf8"))
    if locked != protocol():
        raise ValueError("Code, protocol, assets or numerical environment differ from the lock")
    scene_file = root/"test.jsonl"
    seal = json.loads((root/"seal.json").read_text(encoding="utf8"))
    if seal != dict(scenes=fingerprint(scene_file), protocol=fingerprint(root/"protocol.json")):
        raise ValueError("Frozen input mismatch")
    check_rows(records(scene_file))
    return scene_file


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    root = args.output
    root.mkdir(parents=True, exist_ok=False)
    write_json(root/"protocol.json", protocol())
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks = [pool.submit(generate, name, group, size, base=BASE)
                 for name in ROBOTS for group, size in SIZES.items()]
        rows = [r for task in tasks for r in task.result()]
    check_rows(rows)
    freeze(root/"test.jsonl", rows)
    write_json(root/"seal.json", dict(scenes=fingerprint(root/"test.jsonl"),
                                      protocol=fingerprint(root/"protocol.json")))
    print(verify(root), len(rows))
