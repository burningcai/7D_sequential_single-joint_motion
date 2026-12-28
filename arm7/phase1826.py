"""Retrospective continuous fourth-layer search and separate witness verification."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .audit1822 import DATA, read, trace
from .cover1825 import MAX_BOXES, RADII, TYPES, WIDTH
from .finite1824 import parameterize
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .phase1825 import ROOT as PRIOR
from .refine1826 import PREVIEW, PROBE_LIMIT, solve
from .report1825 import read as check_prior
from .sets175 import placed

ROOT = Path("examples/phase1826")
CAP = 12000
WORKERS = 4


def inputs():
    """The archived path is kept separate from the environment passed to solve."""
    tasks = []
    for scene, row in zip(records(PRIOR/"scenes.jsonl"), check_prior(PRIOR), strict=True):
        v = row["runs"][0]["memo"]
        tasks.append((scene, "cohort72", v["path"]))
    items, trials, audits = read(DATA)
    indices = {item["seed"]: i for i, item in enumerate(items)}
    for r in trace(items, trials, audits):
        if (r["lower"], r["upper"]) == (4, 5):
            i = indices[r["seed"]]
            prior = trials[r["witness_repeat"]-1][i]["results"][r["witness_method"]]
            if len(prior["path"]) != 5:
                raise ValueError("Incorrect historical bound")
            tasks.append((items[i], "gap17", prior["path"]))
    if len(tasks) != 89 or len({t[0]["seed"] for t in tasks}) != 89:
        raise ValueError("Unexpected cohorts")
    return tasks


def settings():
    sources = [Path("arm7")/(m+".py") for m in
               ("refine1826", "phase1826", "cover1825", "orders1825", "finite1824",
                "audit1822", "audit175", "triples1812", "native_arc175", "boxes187")]
    sources += [PRIOR/"hashes.json", Path("docs/phase1826/protocol.md")]
    return dict(cap=CAP, max_boxes=MAX_BOXES, width=WIDTH, radii=list(RADII),
                preview=PREVIEW, probe_limit=PROBE_LIMIT, workers=WORKERS,
                files={p.as_posix(): fingerprint(p) for p in sources})


def verify_path(item, arm, path):
    parameterize(len(arm.degrees), path)
    q = arm.degrees.copy()
    for j, t in path:
        if abs(t-q[j-1]) < 1e-10:
            raise ValueError("Zero or numerically negligible motion")
        q[j-1] = t
    check = check_path(NativeArc(arm), path)
    if check["status"] != "free" or not np.allclose(q, check["endpoint"], rtol=0, atol=1e-8):
        raise ValueError("Sweep verification failed")
    audit = replay(native_model(item["robot"], item["scene"]), item["scene"],
                   dict(target=check["endpoint"], path=path))
    if audit["status"] != "pass":
        raise ValueError("Dense verification failed")
    return dict(path=path, **audit)


def run_case(task):
    item, cohort, prior = task
    arm = placed(item["robot"], item["scene"])
    result = solve(arm, cap=CAP)
    fresh = result.pop("path")
    old = verify_path(item, arm, prior) if prior else None
    new = verify_path(item, arm, fresh) if fresh else None
    upper = min((len(v["path"]) for v in (old, new) if v), default=None)
    if upper is not None and result["lower"] > upper:
        raise ValueError("A verified witness contradicts the lower bound")
    return dict(seed=item["seed"], robot=item["robot"], cohort=cohort,
                search=result, prior=old, fresh=new, lower=result["lower"], upper=upper)


def run(output):
    tasks = inputs()
    cfg = settings()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        pending = [pool.submit(run_case, task) for task in tasks]
        rows = []
        for future in pending:
            row = future.result()
            rows.append(row)
            if len(rows) % 10 == 0 or row["cohort"] == "gap17" or row["seed"] == 38200013:
                print(len(rows), row["seed"], row["lower"], row["upper"], flush=True)
    if cfg != settings():
        raise ValueError("Changed experiment code")
    freeze(output/"cases.jsonl", rows)
    write_json(output/"hashes.json", {f: fingerprint(output/f) for f in ("settings.json", "cases.jsonl")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
