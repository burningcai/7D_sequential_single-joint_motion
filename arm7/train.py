"""Train a policy or evaluate a saved checkpoint on matched test scenarios."""
import argparse
import json
from pathlib import Path

import numpy as np

from .env import ReachEnv
from .policy import FEATURES, Policy, episode, update_batch


def summary(results):
    return {
        "episodes": len(results),
        "success_rate": float(np.mean([r["success"] for r in results])),
        "collision_rate": float(np.mean([r["collision"] for r in results])),
        "blocked_rate": float(np.mean([r["blocked"] for r in results])),
        "mean_rejected": float(np.mean([r["rejected"] for r in results])),
        "mean_final_distance_m": float(np.mean([r["distance"] for r in results])),
        "mean_steps": float(np.mean([r["steps"] for r in results])),
        "mean_return": float(np.mean([r["reward"] for r in results])),
    }


def save(path, obj):
    path.write_text(json.dumps(obj, indent=2, allow_nan=False), encoding="utf-8")


def load_policy(env, path):
    obj = json.loads(Path(path).read_text(encoding="utf-8"))
    if obj["features"] != list(FEATURES):
        raise ValueError("Incompatible policy features")
    return Policy(env, obj["weights"])


def evaluate(env, policy, seed, count, temperature, guard=False):
    return [episode(env, policy, s, np.random.default_rng(s), temperature, guard=guard)[0]
            for s in range(seed, seed + count)]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--iterations", type=int, default=100)
    parser.add_argument("--batch", type=int, default=12)
    parser.add_argument("--lr", type=float, default=.16)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--test-seed", type=int, default=2000000)
    parser.add_argument("--test-count", type=int, default=300)
    parser.add_argument("--output", type=Path, default=Path("runs/default"))
    parser.add_argument("--evaluate", type=Path, help="Skip training and evaluate this JSON policy")
    args = parser.parse_args()
    if min(args.test_count, args.iterations) < 1 or args.batch < 2 or args.lr <= 0:
        parser.error("Use positive counts, lr > 0 and batch >= 2")
    if not args.evaluate and max(args.seed, args.test_seed) < min(
            args.seed + args.iterations * args.batch, args.test_seed + args.test_count):
        parser.error("Training and test seeds overlap")
    out = args.output
    out.mkdir(exist_ok=True, parents=True)
    env = ReachEnv()
    if args.evaluate:
        policy = load_policy(env, args.evaluate)
    else:
        policy = Policy(env)
        rng = np.random.default_rng(args.seed)
        moments = np.zeros((2, len(FEATURES)))
        history = []
        for i in range(args.iterations):
            batch = [episode(env, policy, args.seed + i * args.batch + j, rng)
                     for j in range(args.batch)]
            update_batch(policy, [tr for _, tr in batch], moments, i + 1, args.lr)
            stats = summary([res for res, _ in batch])
            history.append(dict(iteration=i + 1, **stats))
            if (i + 1) % 10 == 0 or i == args.iterations - 1:
                print(f"{i+1:4d}  success={stats['success_rate']:.1%}  "
                      f"collision={stats['collision_rate']:.1%}  "
                      f"return={stats['mean_return']:.2f}", flush=True)
                save(out / "policy.json", dict(features=FEATURES, weights=policy.weights.tolist(),
                     seed=args.seed, iterations=i+1, batch=args.batch, lr=args.lr))
                save(out / "history.json", history)
    baseline = evaluate(env, Policy(env), args.test_seed, args.test_count, 1., guard=True)
    raw = evaluate(env, policy, args.test_seed, args.test_count, .35)
    learned = evaluate(env, policy, args.test_seed, args.test_count, .35, guard=True)
    report = dict(test_seed=args.test_seed, random_guarded=summary(baseline),
                  learned_raw=summary(raw), learned_guarded=summary(learned))
    print(json.dumps(report, indent=2))
    save(out / "metrics.json", report)
    save(out / "episodes.json", learned)


if __name__ == "__main__":
    main()
