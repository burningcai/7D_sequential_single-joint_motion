"""Frozen two-arm comparison on fresh blocked scenes (three robot models)."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
import hashlib
import json
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, write_json
from .phase1819 import (CachedArc, NativeArc, SCHEDULE, WORKERS, cases, native_model,
                        placed, signature as previous_signature, solve, validate)
from .sets175 import ROBOTS, generate

BASE = 36000000
PER_ROBOT = 96
METHODS = ("anytime", "order")
PROTOCOL = Path("docs/phase1820-protocol.md")


def signature():
    cfg = previous_signature()
    for name in ("sets17", "sets175", "scene", "robots17", "ik", "audit12", "phase1820"):
        cfg["code"][name] = fingerprint(Path(__file__).with_name(name+".py"))
    assets = sorted(p for p in Path("arm7/models17").rglob("*") if p.suffix in (".xml", ".stl", ".obj"))
    cfg.update(methods=list(METHODS), base=BASE, per_robot=PER_ROBOT, robots=list(ROBOTS),
               protocol=fingerprint(PROTOCOL), lock=fingerprint(Path("uv.lock")),
               models={p.as_posix(): hashlib.sha256(p.read_bytes()).hexdigest()
                       if p.suffix == ".stl" else fingerprint(p) for p in assets})
    return cfg


def check_scenes(items):
    prior = [v for _, v in cases(200)]
    seeds = {r["seed"] for r in prior}
    layouts = {json.dumps(r["scene"], sort_keys=True) for r in prior}
    if len(items) != len(ROBOTS)*PER_ROBOT:
        raise ValueError("Incomplete cohort")
    for i, name in enumerate(ROBOTS):
        lower = BASE+100000*i+50000
        for row in items[i*PER_ROBOT:(i+1)*PER_ROBOT]:
            layout = json.dumps(row["scene"], sort_keys=True)
            if (row["robot"] != name or row["group"] != "blocked"
                    or not lower <= row["seed"] < BASE+100000*(i+1)
                    or row["seed"] in seeds or layout in layouts
                    or len(row["scene"]["obstacles"]) != 4
                    or len(row["fixed_target"]) != len(row["scene"]["angles"])):
                raise ValueError("Unmatched, unordered or overlapping scene")
            lower = row["seed"]+1
            seeds.add(row["seed"])
            layouts.add(layout)


def orders(repeat):
    rng = np.random.default_rng([1820, repeat])
    for _ in ROBOTS:
        for i in rng.permutation(PER_ROBOT):
            yield METHODS if i < PER_ROBOT//2 else METHODS[::-1]


def trial(item, order, *, repeat, ms):
    target = item["fixed_target"]
    model = native_model(item["robot"], item["scene"])
    arm = placed(item["robot"], item["scene"], target)
    results = {}
    for method in order:
        row, path = solve(method, CachedArc(arm), target, item["seed"], ms)
        row.update(status="no_plan", target=target)
        if path is not None:
            if not 0 <= row["first_ms"] <= row["best_ms"] <= ms:
                raise ValueError("Late publication")
            validate(item, method, NativeArc(arm), model, row, path)
            if abs(row["audit"]["rotation_deg"]-row["upper_deg"]) > 1e-7:
                raise ValueError("Replay cost mismatch")
        results[method] = row
    return dict(seed=item["seed"], robot=item["robot"], repeat=repeat, budget=ms,
                results=results)


def run(folder):
    folder.mkdir(parents=True, exist_ok=False)
    setup = signature()
    write_json(folder/"settings.json", setup)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        tasks = [pool.submit(generate, robot, "blocked", PER_ROBOT, base=BASE) for robot in ROBOTS]
        items = [r for task in tasks for r in task.result()]
        check_scenes(items)
        freeze(folder/"scenes.jsonl", items)
        cfg = dict(mujoco=mj.__version__, numpy=np.__version__,
                   logs={k: fingerprint(folder/k) for k in ("settings.json", "scenes.jsonl")})
        write_json(folder/"config.json", cfg)
        print("Frozen scenes:", len(items), flush=True)
        for ms, repeat in SCHEDULE:
            rows = list(pool.map(partial(trial, repeat=repeat, ms=ms), items, orders(repeat)))
            if setup != signature() or any(fingerprint(folder/k) != v for k, v in cfg["logs"].items()):
                raise ValueError("Changed inputs or source during experiment")
            name = f"r{repeat}.jsonl"
            freeze(folder/name, rows)
            cfg["logs"][name] = fingerprint(folder/name)
            write_json(folder/"config.json", cfg)
            print(name, {m: sum("path" in r["results"][m] for r in rows) for m in METHODS}, flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    run(parser.parse_args().output)
