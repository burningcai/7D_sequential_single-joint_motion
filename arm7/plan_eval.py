"""Paired evaluations and teacher trajectories for short-horizon planning."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .beam import AdaptivePolicy, BeamPolicy
from .compare import metrics
from .eval_multi import paired_change
from .hybrid import HybridPolicy
from .policy import episode
from .ppo import open_policy
from .train import save

PHASE9 = Path("examples/phase9/policy.pt")
MODES = ("raw", "guard", "recovery", "d1", "d3", "d5")


class Timed:
    def __init__(self, agent):
        self.agent = agent
        self.recovery = getattr(agent, "recovery", None)
        self.ms = []

    def choose(self, *args):
        start = perf_counter()
        choice = self.agent.choose(*args)
        self.ms.append((perf_counter()-start)*1000.)
        return choice


def initialize(path):
    global state
    torch.set_num_threads(1)
    state = open_policy(path)
    if state[0].arc is None:
        raise ValueError("Expected a Phase 9 compatible checkpoint")
    state[0].set_level(4)
    # Keep initial lazy library setup out of the timed decisions.
    with torch.inference_mode():
        state[1].model(torch.from_numpy(state[0].reset(seed=0)[0]))


def run_scene(job):
    seed, modes, scene = job
    env, base, temperature = state
    if scene is None:
        env.reset(seed=seed)
        scene = dict(angles=env.scene.initial, goal=env.arm.goal.tolist(), obstacles=env.scene.objects)
    rows = []
    for mode in modes:
        if mode.startswith("d"):
            agent = BeamPolicy(env, base.model, int(mode[1:]))
        elif mode == "adaptive":
            agent = AdaptivePolicy(env, base.model)
        else:
            agent = HybridPolicy(env, base.model, recover=mode == "recovery")
        timed = Timed(agent)
        row, _ = episode(env, timed, seed, np.random.default_rng(seed), temperature,
                         options=scene, guard=mode != "raw")
        row.update(mode=mode, decision_ms=timed.ms, timeout=not (
            row["success"] or row["collision"] or row["blocked"]))
        if isinstance(agent, BeamPolicy):
            row.update(search_ms=[t*1000 for t in agent.times], expanded=agent.expanded)
        if mode == "adaptive":
            row["switched_at"] = agent.switched_at
        rows.append(row)
    return rows


def summarize(records):
    m = metrics(records)
    if "switched_at" in records[0]:
        m["planned_episodes"] = sum(r["switched_at"] is not None for r in records)
    for field in ("decision_ms", "search_ms"):
        times = [t for r in records for t in r.get(field, [])]
        if times:
            m[field] = dict(mean=float(np.mean(times)), median=float(np.median(times)),
                            p95=float(np.percentile(times, 95)))
    m["ms_per_episode"] = float(np.mean([sum(r["decision_ms"]) for r in records]))
    return m


def evaluate(path, output, modes, seed, count, workers, cohort=None):
    if count < 1 or workers < 1 or len(set(modes)) != len(modes):
        raise ValueError("Use positive counts and unique modes")
    if cohort:
        jobs = [(r["seed"], modes, {k:r[k] for k in ("angles", "goal", "obstacles")})
                for r in map(json.loads, cohort.read_text(encoding="utf-8").splitlines())]
    else:
        jobs = [(s, modes, None) for s in range(seed, seed+count)]
    if not jobs or len(set(j[0] for j in jobs)) != len(jobs):
        raise ValueError("Expected unique scenes")
    output.mkdir(parents=True, exist_ok=True)
    by_mode = {m: [] for m in modes}
    report = dict(policy=str(path), workers=workers, count=len(jobs),
                  cohort=str(cohort) if cohort else None, seed=None if cohort else seed,
                  width=8, proposals=8, gamma=.97, modes={}, paired={})
    with ProcessPoolExecutor(workers, initializer=initialize, initargs=(path,)) as pool, (
            output/"episodes.jsonl").open("w", encoding="utf-8") as log:
        for i, group in enumerate(pool.map(run_scene, jobs), 1):
            for r in group:
                by_mode[r["mode"]].append(r)
                log.write(json.dumps(r, allow_nan=False)+"\n")
            if i % 50 == 0:
                log.flush()
                print(i, "/", len(jobs), {m:sum(r["success"] for r in rs)
                                          for m, rs in by_mode.items()}, flush=True)
    for mode, rows in by_mode.items():
        report["modes"][mode] = summarize(rows)
        if "d3" in by_mode and mode != "d3":
            report["paired"][mode+"_to_d3"] = {
                k: paired_change(rows, by_mode["d3"], k) for k in ("success", "collision", "timeout")}
    save(output/"metrics.json", report)
    return report


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=PHASE9)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--modes", nargs="+", choices=MODES+("adaptive",), default=list(MODES[:-1]))
    p.add_argument("--cohort", type=Path)
    p.add_argument("--seed", type=int, default=10100000)
    p.add_argument("--count", type=int, default=400)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    evaluate(args.policy, args.output, args.modes, args.seed, args.count, args.workers, args.cohort)


if __name__ == "__main__":
    main()
