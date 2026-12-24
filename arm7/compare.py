"""Compare reach policies on identical scenes with and without pre-checks."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch

from .env import ReachEnv
from .hybrid import HybridPolicy, load_hybrid
from .ppo import load_ppo
from .train import evaluate, load_policy, save, summary

MOTION_KEYS = ("time_s", "rotation_deg", "steps", "distance", "micro_steps", "reversals")


def metrics(rows):
    successful = [row for row in rows if row["success"]]
    timeout = sum(not (r["success"] or r["collision"] or r["blocked"]) for r in rows)
    report = dict(summary(rows), successes=len(successful), timeouts=timeout,
                  assisted=sum(r["recovery_steps"] > 0 for r in rows),
                  blocked=sum(r["blocked"] for r in rows),
                  collisions=sum(r["collision"] for r in rows))
    for k in MOTION_KEYS:
        report["mean_" + k] = float(np.mean([r[k] for r in rows]))
        report["successful_mean_" + k] = (float(np.mean([r[k] for r in successful]))
                                           if successful else None)
    return report


def paired_metrics(linear, ppo, names=("linear", "ppo")):
    """Compare motion costs on the same completed tasks, not on different subsets."""
    both = [(a, b) for a, b in zip(linear, ppo, strict=True) if a["success"] and b["success"]]
    report = {"both_succeeded": len(both)}
    for index, name in enumerate(names):
        report[name + "_only"] = sum(r["success"] for r in (linear, ppo)[index]) - len(both)
        report[name] = {
            k: float(np.mean([pair[index][k] for pair in both])) if both else None
            for k in MOTION_KEYS
        }
    return report


def compare(path, baseline, seed, count, output, temperature=None, hybrid=None,
            efficient=None, control=None):
    torch.set_num_threads(1)
    env = ReachEnv()
    ppo, saved_temp = load_ppo(env, path)
    temp = saved_temp if temperature is None else temperature
    linear = load_policy(env, baseline)
    output.mkdir(exist_ok=True, parents=True)
    result = dict(seed=seed, count=count, ppo_temperature=temp, linear_temperature=.35,
                  ppo=str(path), linear=str(baseline))
    detail = []
    reference = None
    policies = [("linear", linear, .35), ("ppo", ppo, temp)]
    if efficient and not hybrid:
        hybrid = Path("examples/hybrid/policy.pt")
    for label, checkpoint in (("hybrid", hybrid), ("control", control), ("efficient", efficient)):
        if not checkpoint:
            continue
        agent, saved_temp = load_hybrid(ReachEnv(hybrid=True), checkpoint)
        tau = saved_temp if temperature is None else temperature
        policies.append((label, agent, tau))
        if label == "efficient":
            policies.append(("recovery", HybridPolicy(agent.env, agent.model, recover=True), tau))
        result[label] = str(checkpoint)
        result[label + "_temperature"] = tau
    by_policy = {}
    for name, policy, tau in policies:
        for guard in (False, True):
            if name == "recovery" and not guard:
                continue
            key = name + ("_guarded" if guard else "_raw")
            rows = evaluate(policy.env, policy, seed, count, tau, guard=guard)
            scenes = [(r["seed"], r["goal"], r["obstacle"]) for r in rows]
            if reference is None:
                reference = scenes
            elif reference != scenes:
                raise RuntimeError("Mismatched test scenes")
            result[key] = m = metrics(rows)
            suffix = "guarded" if guard else "raw"
            by_policy[name, guard] = rows
            pairs = {"ppo": [("linear", "paired")],
                     "hybrid": [("ppo", "paired_hybrid")],
                     "recovery": [("efficient", "paired_recovery"), ("hybrid", "paired_final")],
                     "efficient": [("hybrid", "paired_efficient"),
                                   ("control", "paired_control")]}
            for other, title in pairs.get(name, []):
                if (other, guard) in by_policy:
                    result[f"{title}_{suffix}"] = paired_metrics(
                        by_policy[other, guard], rows, names=(other, name))
            for row in rows:
                detail.append(dict(policy=name, guard=guard,
                                   **{k: json.dumps(v) if isinstance(v, list) else v
                                      for k, v in row.items()}))
            print(f"{key:16}  success={m['successes']}/{count}  "
                  f"collisions={m['collisions']}  timeouts={m['timeouts']}  blocked={m['blocked']}  "
                  f"distance={m['mean_final_distance_m']:.4f} m", flush=True)
    save(output / "comparison.json", result)
    with (output / "episodes.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=list(detail[0]))
        writer.writeheader()
        writer.writerows(detail)
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--policy", type=Path, default=Path("examples/ppo/policy.pt"),
                   help="Discrete PPO checkpoint")
    p.add_argument("--hybrid", type=Path, help="Also evaluate this hybrid PPO checkpoint")
    p.add_argument("--efficient", type=Path, help="Evaluate motion-cost fine-tuning vs hybrid")
    p.add_argument("--control", type=Path, help="Matched fine-tuning with original rewards")
    p.add_argument("--baseline", type=Path, default=Path("examples/policy.json"))
    p.add_argument("--seed", type=int, default=2000000)
    p.add_argument("--count", type=int, default=300)
    p.add_argument("--output", type=Path)
    p.add_argument("--temperature", type=float)
    args = p.parse_args()
    if args.count < 1 or args.seed < 0 or (args.temperature is not None and args.temperature < 0):
        p.error("Use a positive count and nonnegative seed and temperature")
    compare(args.policy, args.baseline, args.seed, args.count,
            args.output or (args.efficient or args.control or args.hybrid or args.policy).parent / "eval",
            args.temperature, args.hybrid, args.efficient, args.control)


if __name__ == "__main__":
    main()
