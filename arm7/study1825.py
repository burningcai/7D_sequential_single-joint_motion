"""Run the supplementary Phase 18.25 ablations on the existing paired inputs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ablate1825 import VARIANTS, run_search
from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .phase1825 import ROOT, REPEATS, WORKERS, settings
from .report1825 import read
from .sets175 import DATA, placed
from .sparse1811 import small_supports

OUT = ROOT/"ablation"
PLAN = Path("docs/phase1825/ablation_plan.md")
SNAPSHOTS = (200, 1000)


def config():
    paths = [PLAN, ROOT/"hashes.json", *(Path("arm7")/(s+"1825.py") for s in
             ("ablate", "wordbb", "study", "report"))]
    return dict(original=settings(), files={p.as_posix(): fingerprint(p) for p in paths},
                variants=list(VARIANTS), snapshots_ms=list(SNAPSHOTS), repeats=REPEATS,
                workers=WORKERS, resampling_seed=18250)


def schedule(seed, repeat):
    shift = (seed+repeat) % len(VARIANTS)
    order = VARIANTS[shift:]+VARIANTS[:shift]
    return order[::-1] if repeat == 1 else order


def trial(scene, rounds=REPEATS):
    arm = placed(scene["robot"], scene["scene"])
    bg, _ = small_supports(arm)
    runs = []
    for r in range(rounds):
        runs.append({m: run_search(arm, m) for m in schedule(scene["seed"], r)})
    hits = {v["path"] for run in runs for v in run.values() if v["path"]}
    audits = []
    if hits:
        arc = NativeArc(arm)
        model = native_model(scene["robot"], scene["scene"])
        if max([bg]+[v["lower"] for run in runs for v in run.values()]) > min(map(len, hits)):
            raise AssertionError("A lower bound contradicts a verified path")
        for path in sorted(hits):
            check = check_path(arc, path)
            if check["status"] != "free":
                raise AssertionError("Witness failed arc replay")
            audit = replay(model, scene["scene"], dict(path=path, target=check["endpoint"]))
            if audit["status"] != "pass":
                raise AssertionError("Witness failed dense replay")
            audits.append(dict(path=path, **audit))
    return dict(seed=scene["seed"], robot=scene["robot"], geometric=bg, runs=runs, audits=audits)


def run(output):
    cfg = config()
    read(ROOT)
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    smoke = [trial(i, 1) for i in records(DATA/"dev.jsonl") if i["seed"] in
             (22000022, 22100000, 22200000)]
    freeze(output/"smoke.jsonl", smoke)
    print("Development smoke passed", flush=True)
    rows = []
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for row in pool.map(trial, records(ROOT/"scenes.jsonl")):
            rows.append(row)
            if len(rows) % 6 == 0:
                print(len(rows), "scenes", flush=True)
    freeze(output/"trials.jsonl", rows)
    if cfg != config():
        raise AssertionError("Solver changed during run")
    write_json(output/"hashes.json", {n: fingerprint(output/n) for n in
                                      ("settings.json", "smoke.jsonl", "trials.jsonl")})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
