"""Paired online planning runs. Read development scenes only, never prior paths."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
from functools import partial
from hashlib import sha256
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

import numpy as np

from .audit12 import fingerprint, freeze, write_json
from .online1814 import CachedArc, POLICIES, Profile, plan
from .phase175 import NativeArc, native_model, placed, validate
from .phase1811 import BUDGET, DATA as PRIOR, REPEATS, WORKERS, dev, settings as prior_settings
from .sparse1811 import plan as sparse

DATA = Path("examples/phase1814")
METHODS = ("sparse", *POLICIES)
CLOCK = Profile()


def groups():
    with ZipFile(PRIOR/"logs.zip") as z:
        raw = z.read("fresh.jsonl").replace(b"\r\n", b"\n")
        if sha256(raw).hexdigest() != json.loads(z.read("config.json"))["fresh.jsonl"]:
            raise ValueError("Development inputs changed")
    return {"dev": dev(), "fresh": [json.loads(line) for line in raw.splitlines()]}


def settings():
    cfg = prior_settings()
    cfg["methods"] = list(METHODS)
    cfg["repeats"] = list(REPEATS)
    cfg["clock"] = asdict(CLOCK)
    cfg["scenes"] = {key: sha256(json.dumps(items, sort_keys=True).encode()).hexdigest()
                     for key, items in groups().items()}
    for k in ("online1814", "phase1814", "timing1813", "controller", "compare13",
              "baselines", "intervals", "audit175"):
        cfg["code"][k] = fingerprint(Path("arm7")/(k+".py"))
    return cfg


def measure(arm, seed, method, ms):
    arc = CachedArc(arm)
    before = perf_counter()
    if method == "sparse":
        r = sparse(arc, seed, ms=ms)
    else:
        r = plan(arc, seed, policy=method, ms=ms, profile=CLOCK)
    elapsed = 1000*(perf_counter()-before)
    if r["method"] != method or elapsed < r["ms"]:
        raise ValueError("Inconsistent clock")
    events = r["events"]
    trace = []
    for e in events:
        t = CLOCK.cost(arm.degrees, e["path"])["total_s"]
        if (e["ms"] > ms or e["ms"] > r.get("deadline_ms", ms)+1e-8
                or (method != "sparse" and (t != e["total_s"] or (trace and t >= trace[-1][1])))
                or (trace and e["ms"] < trace[-1][0])):
            raise ValueError("Late or inconsistent event")
        trace.append([e["ms"], t])
    return dict(ms=elapsed, deadline_ms=r.get("deadline_ms", ms), stop=r["stop"],
                checks=r["checks"], attempts=r["attempts"], pruned=r["pruned"],
                renewals=r.get("renewals", 0), lower_s=r.get("lower_s"), trace=trace,
                path=events[-1]["path"] if events else None,
                stage=events[-1]["stage"] if events else None)


def trial(item, repeat, methods=METHODS, ms=BUDGET):
    if item["group"] != "position" or "fixed_target" in item:
        raise ValueError("Position-only benchmark")
    name, scene, seed = item["robot"], item["scene"], item["seed"]
    arm = placed(name, scene)
    order = list(methods)
    np.random.default_rng(seed+repeat*100000000).shuffle(order)
    results = {m: measure(arm, seed, m, ms) for m in order}
    checker, independent, checked = NativeArc(arm), native_model(name, scene), {}
    for m, r in results.items():
        if r["path"] is None:
            continue
        path = tuple(map(tuple, r["path"]))
        if path not in checked:
            q = list(scene["angles"])
            for j, t in path:
                q[j-1] = t
            check = validate(item, m, checker, independent, dict(target=q), path)
            if tuple(check["path"]) != path:
                raise ValueError("Noncanonical commands")
            checked[path] = check["audit"]["error_mm"]
        cost = CLOCK.cost(scene["angles"], path)
        if (abs(r["trace"][-1][1]-cost["total_s"]) > 1e-7
                or (r["lower_s"] or 0.) > cost["total_s"]+1e-7):
            raise ValueError("Inconsistent execution cost")
        r.update(cost, error_mm=checked[path], combined_s=cost["total_s"]+r["ms"]/1000)
    return dict(seed=seed, robot=name, repeat=repeat, results=results)


def run(output):
    cfg = settings()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    files = ["settings.json"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for rep in REPEATS:
            for group, items in groups().items():
                rows = list(pool.map(partial(trial, repeat=rep), items))
                name = f"{group}{rep}.jsonl"
                files.append(name)
                freeze(output/name, rows)
                print(name, {m: sum(row["results"][m]["path"] is not None for row in rows)
                             for m in METHODS}, flush=True)
    if cfg != settings():
        raise ValueError("Benchmark changed during run")
    write_json(output/"config.json", {name: fingerprint(output/name) for name in files})


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    parser.add_argument("--method", choices=METHODS, default="adaptive")
    args = parser.parse_args()
    if args.output:
        run(args.output)
    else:
        item = next((v for items in groups().values() for v in items if v["seed"] == args.seed), None)
        if not item:
            parser.error("Unknown development seed")
        print(json.dumps(trial(item, 1, (args.method,)), indent=2, allow_nan=False))
