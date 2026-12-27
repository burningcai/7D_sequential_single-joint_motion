"""Follow-up on new development seeds. Extend a window for promising pending detours."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import partial
from pathlib import Path
from time import perf_counter

import numpy as np

from .baselines import Budget, Exhausted
from .online1814 import CachedArc, Online
from .phase1814 import (BUDGET, CLOCK, DATA, REPEATS, WORKERS, NativeArc, fingerprint, freeze,
                        measure, native_model, placed, settings, validate, write_json)
from .sets175 import ROBOTS, generate

BASE = 35000000
METHODS = ("sparse", "adaptive", "full", "guard")
SHARE = .10
MAX_EXTRA_MS = 100.


class Guard(Online):
    def deadline(self, now):
        # A small improvement must not retroactively cancel the extension
        # during which it was found. The first event starts the base window.
        previous = self.meter.ms if self.reference is not None else 0.
        super().deadline(now)
        self.meter.ms = max(self.meter.ms, previous)

    def extend(self):
        if not self.events or not self.pending or self.meter.elapsed >= self.meter.ms:
            return
        bound = min(p.priority() for p in self.pending)
        # Total allowance from the FIRST solution. Never repeatedly charge
        # the same optimistic improvement for another window.
        extra = min(MAX_EXTRA_MS, SHARE*1000*max(0., self.key-bound))
        until = min(self.cap, self.events[0]["ms"]+extra)
        if until > self.meter.ms:
            self.meter.ms = until
            self.extensions += 1

    def offer(self, q):
        super().offer(q)
        self.extend()

    def advance(self):
        self.extend()
        return super().advance()


def guarded(arm, seed, ms=BUDGET):
    if arm.meter is not None or not np.isfinite(ms) or ms <= 0:
        raise ValueError("Invalid meter or budget")
    arc = CachedArc(arm)
    before = perf_counter()
    meter = arm.meter = Budget(ms=ms)
    try:
        s = Guard(arc, "adaptive", CLOCK)
        s.extensions = 0
        try:
            stop = s.search(seed)
        except Exhausted:
            stop = "window" if meter.ms < ms else "time"
        finally:
            s.close()
    finally:
        arm.meter = None
    elapsed = 1000*(perf_counter()-before)
    best = s.events[-1] if s.events else None
    return dict(ms=elapsed, deadline_ms=meter.ms, checks=meter.checks, attempts=meter.attempts,
                stop=stop, renewals=s.renewals, extensions=s.extensions, pruned=s.pruned,
                lower_s=s.floor+s.lower*CLOCK.delay, trace=[[p["ms"], p["total_s"]] for p in s.events],
                stage=best["stage"] if best else None, path=best["path"] if best else None)


def trial(item, repeat):
    scene, seed, robot = item["scene"], item["seed"], item["robot"]
    arm = placed(robot, scene)
    order = list(METHODS)
    np.random.default_rng(seed+repeat*100000000).shuffle(order)
    results = {m: guarded(arm, seed) if m == "guard" else measure(arm, seed, m, BUDGET) for m in order}
    checker, model, cache = NativeArc(arm), native_model(robot, scene), {}
    for method, r in results.items():
        if r["path"] is None:
            continue
        path = tuple(map(tuple, r["path"]))
        if path not in cache:
            end = list(scene["angles"])
            for j, t in path:
                end[j-1] = t
            result = validate(item, method, checker, model, dict(target=end), path)
            if tuple(result["path"]) != path:
                raise ValueError("Unexpected command merge")
            cache[path] = result["audit"]["error_mm"]
        costs = CLOCK.cost(scene["angles"], path)
        r.update(costs, error_mm=cache[path], combined_s=costs["total_s"]+r["ms"]/1000)
    return dict(seed=seed, robot=robot, repeat=repeat, results=results)


def protocol():
    cfg = settings()
    cfg.update(base=BASE, methods=list(METHODS), share=SHARE, max_extra_ms=MAX_EXTRA_MS)
    cfg["code"]["guard1814"] = fingerprint(Path(__file__))
    return cfg


def run(output):
    cfg = protocol()
    output.mkdir(parents=True, exist_ok=False)
    write_json(output/"settings.json", cfg)
    files = ["settings.json", "scenes.jsonl"]
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        sets = pool.map(partial(generate, group="position", count=cfg["per_robot"], base=BASE), ROBOTS)
        items = [v for part in sets for v in part]
        freeze(output/"scenes.jsonl", items)
        for repeat in REPEATS:
            rows = list(pool.map(partial(trial, repeat=repeat), items))
            name = f"repeat{repeat}.jsonl"
            files.append(name)
            freeze(output/name, rows)
            print(name, {m: sum(r["results"][m]["path"] is not None for r in rows)
                         for m in METHODS}, flush=True)
    if protocol() != cfg:
        raise ValueError("Protocol changed")
    write_json(output/"config.json", {k: fingerprint(output/k) for k in files})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    run(p.parse_args().output)
