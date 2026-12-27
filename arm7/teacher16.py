"""Frozen supervised examples from Phase 15. Only use new seeds and verified split paths."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit12 import Verifier, write_json
from .baselines import Budget
from .env import ReachEnv
from .guide16 import timing
from .ik import IKSolver
from .intervals import ArcChecker
from .phase15 import RESOLUTION
from .propagate15 import Propagation
from .sets12 import generate

START = 18000000
VALID = 19000000
BITS = ((np.arange(128)[:, None] >> np.arange(7)) & 1).astype(np.float32)


def features(search):
    """Inference uses only the current scene, selected IK solution and direct subsets."""
    scene = search.arc.scene
    f = BITS[list(search.forward)].mean(0)
    b = BITS[list(search.backward)].mean(0)
    return np.concatenate((search.start/180., search.goal/180., (search.goal-search.start)/90.,
                           scene.tokens.ravel(), scene.link_features()[:28], f, b)).astype(np.float32)


def init():
    global env, checker, verifier
    env = ReachEnv(hybrid=True, multi=True)
    checker = ArcChecker(env.scene, resolution=RESOLUTION)
    verifier = Verifier()


def teach(row):
    seed, scene = row["seed"], row["scene"]
    env.reset(options=scene)
    arm = env.arm
    arm.meter = Budget(checks=100000)
    try:
        goal = next((q for _, q in IKSolver(arm).candidates(np.random.default_rng(seed))), None)
        if goal is None:
            return "no_endpoint", None
        expert = Propagation(checker, goal, warm=False, epsilon=.1)
        path = expert.run()
        if expert.stop != "bounded" or expert.move is None:
            return expert.stop, None
        if not verifier.replay(scene, path, clearance=False)["success"]:
            return "rejected", None
        move = expert.move
        j = move["joint"]-1
        s, b = timing(path, move)
        phases = np.where(BITS[s], 0, np.where(BITS[b], 1, 2))
        phases[j] = -100
        return "accepted", (seed, features(expert), j, move["angle"], phases)
    finally:
        arm.meter = None


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--train", type=int, default=8192)
    p.add_argument("--valid", type=int, default=1024)
    p.add_argument("--workers", type=int, default=10)
    args = p.parse_args()
    if not 0 < args.train <= VALID-START or args.valid < 1 or args.workers < 1:
        p.error("Require nonempty, disjoint splits")
    args.output.mkdir(parents=True, exist_ok=False)
    stats = {}
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        for name, seed, n in (("train", START, args.train), ("valid", VALID, args.valid)):
            data, counts = [], Counter()
            for i, (status, item) in enumerate(pool.map(teach, generate(seed, n), chunksize=4), 1):
                counts[status] += 1
                if item is not None:
                    data.append(item)
                if not i % 1024 or i == n:
                    print(name, i, counts, flush=True)
            if not data:
                raise ValueError("No eligible split paths")
            arrays = dict(zip(("seed", "x", "joint", "angle", "phases"), map(np.asarray, zip(*data))))
            np.savez_compressed(args.output/(name+".npz"), **arrays)
            stats[name] = dict(first_seed=seed, count=n, statuses=dict(counts),
                               joints=np.bincount(arrays["joint"], minlength=7).tolist())
    write_json(args.output/"data.json", stats)


if __name__ == "__main__":
    main()
