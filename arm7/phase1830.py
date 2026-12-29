"""Freeze before generating scenes, run all paired trials, and retain checkpoints."""
import argparse
from concurrent.futures import ProcessPoolExecutor, as_completed
from functools import lru_cache
import json
import os
from pathlib import Path
from statistics import NormalDist
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from .audit12 import fingerprint, freeze, records, write_json
from .audit175 import check_path
from .audit1822 import read, DATA
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .phase1821 import verify
from .phase1822 import previous
from .search1830 import BATCH, CUTS, METHODS, PROBES, RADII, SLICE, WIDTH, search
from .sets175 import ROBOTS, generate, placed

ROOT = Path("examples/phase1830")
BASE, N, REPS, WORKERS = 39000000, 100, 3, 8
SEED, DRAWS = 1830, 20000
PLAN = Path("docs/phase1830/protocol.md")
PILOT = Path("examples/phase1825/scenes.jsonl")
THREADS = ("OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS", "OMP_NUM_THREADS")


def power(discordance, effect):
    """Two-sided normal planning approximation for one paired outcome per scene."""
    shift = effect*(N*len(ROBOTS)/(discordance-effect**2))**.5
    return NormalDist().cdf(shift-1.96)+NormalDist().cdf(-shift-1.96)


def settings():
    paths = [PLAN, PILOT, *(Path("arm7")/(name+".py") for name in
             ("phase1830", "search1830", "report1830", "phase1822", "report1822",
              "audit1822", "finite1824", "orders1825", "cover1825", "ablate1825", "wordbb1825"))]
    return dict(base=BASE, per_robot=N, robots=list(ROBOTS), repeats=REPS, workers=WORKERS,
                methods=list(METHODS), cuts_ms=list(CUTS), primary_ms=1000,
                batch=BATCH, probes=PROBES, slice_ms=SLICE*1000, width=WIDTH, radii=list(RADII),
                draws=DRAWS, seed=SEED, lock1821=verify(),
                power=[dict(discordance=r, effect=d, approx=power(r, d))
                       for r in (.1, .2) for d in (.05, .08)],
                files={p.as_posix(): fingerprint(p) for p in paths})


def history(items):
    old = previous()+read(DATA)[0]+records(PILOT)
    key = lambda s: json.dumps(s["scene"], sort_keys=True, allow_nan=False)
    seeds = {s["seed"] for s in old}
    layouts = {key(s) for s in old}
    expected = [(m, BASE+100000*i+j) for i, m in enumerate(ROBOTS) for j in range(N)]
    if ([(s["robot"], s["seed"]) for s in items] != expected
            or len(set(map(key, items))) != len(items)
            or any(s["seed"] in seeds or key(s) in layouts or s["group"] != "position"
                   or "fixed_target" in s or len(s["scene"]["obstacles"]) != 4 for s in items)):
        raise ValueError("Cohort, exclusions or layout mismatch")
    return len(old)


@lru_cache(None)
def orders(robot, repeat):
    rng = np.random.default_rng([SEED, list(ROBOTS).index(robot), repeat])
    slots = []
    for _ in range(N//4):
        perm = tuple(METHODS[i] for i in rng.permutation(4))
        slots.extend(perm[i:]+perm[:i] for i in range(4))
    rng.shuffle(slots)
    return slots


def schedule(item, repeat):
    return orders(item["robot"], repeat)[item["seed"] % 100000]


def witness_audits(item, arm, runs):
    paths = {v["path"] for r in runs for v in r.values() if v["path"]}
    if not paths:
        return []
    arc = NativeArc(arm)
    model = native_model(item["robot"], item["scene"])
    audits = []
    for path in sorted(paths):
        q = arm.degrees.copy()
        for axis, t in path:
            if t == q[axis-1]:
                raise ValueError("Zero motion")
            q[axis-1] = t
        a = check_path(arc, path)
        if a["status"] != "free" or not np.allclose(q, a["endpoint"], atol=1e-8, rtol=0):
            raise ValueError("Arc failure")
        b = replay(model, item["scene"], dict(path=path, target=a["endpoint"]))
        if b["status"] != "pass":
            raise ValueError("Dense replay failed")
        audits.append(dict(path=path, **b))
    return audits


def trial(item):
    arm = placed(item["robot"], item["scene"])
    runs = [{m: search(arm, m) for m in schedule(item, i)} for i in range(REPS)]
    return dict(seed=item["seed"], robot=item["robot"], runs=runs,
                audits=witness_audits(item, arm, runs))


def warm():
    item = records(PILOT)[0]
    arm = placed(item["robot"], item["scene"])
    for m in METHODS:
        search(arm, m, limit=100)


def checkpoint(root, item, digest):
    path = root/f"{item['seed']}.json"
    if not path.exists():
        row = dict(lock=digest, result=trial(item))
        temp = path.with_suffix(".partial")
        write_json(temp, row)
        temp.replace(path)
    saved = json.loads(path.read_bytes())
    if saved["lock"] != digest or saved["result"]["seed"] != item["seed"]:
        raise ValueError("Stale checkpoint")
    return saved["result"]


def run(root, resume=False):
    cfg = settings()
    lock = root/"lock.json"
    if json.loads(lock.read_bytes()) != cfg or (root/"logs.zip").exists():
        raise ValueError("Frozen input mismatch or finished archive")
    for var in THREADS:
        os.environ[var] = "1"
    work = root/"work"
    if not resume:
        work.mkdir()
        items = [s for name in ROBOTS for s in generate(name, "position", N, base=BASE)]
        history(items)
        freeze(work/"scenes.jsonl", items)
        write_json(work/"source.json", dict(lock=fingerprint(lock), scenes=fingerprint(work/"scenes.jsonl")))
    source = json.loads((work/"source.json").read_bytes())
    if source != dict(lock=fingerprint(lock), scenes=fingerprint(work/"scenes.jsonl")):
        raise ValueError("Scene archive changed")
    items = records(work/"scenes.jsonl")
    print(len(items), "fresh, checked against", history(items), "previous", flush=True)
    attempts = work/"attempts.txt"
    with attempts.open("a", encoding="utf8") as f:
        f.write(f"{len(list(work.glob('[0-9]*.json')))} completed at launch\n")
    rows = {}
    with ProcessPoolExecutor(WORKERS, initializer=warm) as pool:
        futures = [pool.submit(checkpoint, work, items[i], fingerprint(work/"source.json"))
                   for i in np.random.default_rng(SEED).permutation(len(items))]
        for job in as_completed(futures):
            row = job.result()
            rows[row["seed"]] = row
            if len(rows) % 15 == 0:
                print(len(rows), "paired scenes complete", flush=True)
    if settings() != cfg or fingerprint(work/"scenes.jsonl") != source["scenes"]:
        raise ValueError("Input drift")
    stream = "".join(json.dumps(rows[s["seed"]], separators=(",", ":"), allow_nan=False)+"\n"
                     for s in items)
    with ZipFile(root/"logs.zip", "x", compression=ZIP_DEFLATED) as z:
        z.writestr("trials.jsonl", stream)
        for f in ("scenes.jsonl", "source.json", "attempts.txt"):
            z.write(work/f, f)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("command", choices=("freeze", "run", "resume"))
    parser.add_argument("--root", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "freeze":
        config = settings()
        args.root.mkdir(parents=True, exist_ok=False)
        write_json(args.root/"lock.json", config)
        print(fingerprint(args.root/"lock.json"))
    else:
        run(args.root, args.command == "resume")
