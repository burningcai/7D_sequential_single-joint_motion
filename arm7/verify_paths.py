"""Find and independently replay one successful absolute-angle queue per failure."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .beam import BeamPolicy
from .diagnose import COHORT
from .plan_eval import MODES, PHASE9
from .policy import episode
from .ppo import open_policy


def verify(env, scene, commands):
    env.reset(options=scene)
    if not 1 <= len(commands) <= env.horizon:
        raise ValueError("Invalid path length")
    distances = [env.distance]
    for j, target in commands:
        if distances[-1] <= env.tolerance:
            raise ValueError("Command after success")
        before = env.arm.degrees
        env.arm.execute([(j, target)])
        before[j-1] = target
        np.testing.assert_allclose(env.arm.degrees, before, atol=1e-7, rtol=0.)
        distances.append(float(np.linalg.norm(env.arm.tcp - env.arm.goal)))
    if distances[-1] > env.tolerance:
        raise ValueError("Trajectory missed target")
    return distances


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--log", type=Path, default=Path("runs/ppo/phase10/failures/episodes.jsonl"))
    parser.add_argument("--cohort", type=Path, default=COHORT)
    parser.add_argument("--output", type=Path, default=COHORT.parent)
    args = parser.parse_args()
    torch.set_num_threads(1)
    env, agent, tau = open_policy(PHASE9)
    records = {(r["seed"], r["mode"]):r
               for r in map(json.loads, args.log.read_text(encoding="utf-8").splitlines())}
    results = []
    for scene in map(json.loads, args.cohort.read_text(encoding="utf-8").splitlines()):
        seed = scene["seed"]
        trials = {m:records[seed, m] for m in MODES}
        for trial in trials.values():
            if any(scene[k] != trial[k] for k in ("goal", "obstacles", "angles")):
                raise ValueError(f"Scene mismatch at {seed}")
        if trials["raw"]["commands"] != scene["commands"]:
            raise ValueError(f"Phase 9 trajectory mismatch at {seed}")
        source = next((m for m in ("d3", "d5", "d1", "guard", "recovery")
                       if trials[m]["success"]), None)
        if source:
            commands = trials[source]["commands"]
        else:
            # Additional diagnosis only. Never mix retries into fixed-budget test scores.
            for depth, width in [(4, 8), (5, 16), (3, 24), (4, 32), (5, 48)]:
                planner = BeamPolicy(env, agent.model, depth, width)
                row, _ = episode(env, planner, seed, np.random.default_rng(seed), tau,
                                 options=scene, guard=True)
                if row["success"]:
                    source = f"extra_d{depth}_w{width}"
                    commands = row["commands"]
                    break
        result = dict(seed=seed, cause=scene["cause"], **{m:int(r["success"]) for m,r in trials.items()},
                      source=source, steps=None, final_cm=None)
        if source:
            ds = verify(env, scene, commands)
            result.update(steps=len(commands), final_cm=round(ds[-1]*100, 4),
                          commands=commands, distances_m=ds)
        results.append(result)
    args.output.mkdir(exist_ok=True, parents=True)
    (args.output/"solutions.jsonl").write_text("".join(json.dumps(r)+"\n" for r in results),
                                              encoding="utf-8")
    with (args.output/"failures.csv").open("w", newline="", encoding="utf-8-sig") as f:
        writer = csv.DictWriter(f, ["seed", "cause", *MODES, "source", "steps", "final_cm"],
                                extrasaction="ignore")
        writer.writeheader()
        writer.writerows(results)
    print("Verified", sum(bool(r["source"]) for r in results), "of", len(results))


if __name__ == "__main__":
    main()
