"""Independently recheck hard-group command and travel bounds via dyadic subdivision."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit12 import Verifier, fingerprint, records, write_json
from .env import ReachEnv
from .exclude15 import verify
from .ik import IKSolver
from .intervals import ArcChecker
from .phase14 import SOURCES


def init():
    global env, arc, audit
    env = ReachEnv(hybrid=True, multi=True)
    arc = ArcChecker(env.scene, resolution=1e-5)
    audit = Verifier()


def validate(job):
    item, row = job
    seed, scene = item["seed"], item["scene"]
    arc.unknown = 0
    env.reset(options=scene)
    goal = next((q for _, q in IKSolver(env.arm).candidates(np.random.default_rng(seed))), None)
    if goal is None:
        if row["status"] != "no_endpoint":
            raise AssertionError("Mismatched IK result")
        return dict(seed=seed, status="no_endpoint")
    np.testing.assert_allclose(goal, row["target"], atol=1e-10, rtol=0)
    base = float(np.abs(goal-env.arm.degrees).sum())
    if row["status"] == "excluded":
        result = verify(arc, goal)
        return dict(seed=seed, status="excluded" if result["excluded"] else "unresolved", **result)
    if row["status"] != "verified" or not row["bounded"]:
        return dict(seed=seed, status="not_bounded")
    replay = audit.replay(scene, row["path"], clearance=False)
    q = env.arm.data.qpos.copy()
    for j, t in row["path"]:
        if not arc.can_execute_from(q, j, t):
            raise AssertionError("Unverified motion")
        q[j-1] = np.deg2rad(t)
    np.testing.assert_allclose(np.rad2deg(q), goal, atol=1e-8, rtol=0)
    if not replay["success"] or len(row["path"]) != 8:
        raise AssertionError("Expected a verified eight-command solution")
    # Independently check that no solution can improve this path by 0.1 degree.
    cap = replay["rotation_deg"]-base-.1
    if cap < 0:
        if IKSolver(env.arm, edge_check=arc.can_execute_from).order(goal) is not None or arc.unknown:
            return dict(seed=seed, status="unresolved")
        return dict(seed=seed, status="triangle", gap_deg=cap+.1)
    result = verify(arc, goal, min_width=.0001, max_extra=cap)
    return dict(seed=seed, status="bounded" if result["excluded"] else "unresolved",
                max_extra=cap, **result)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Phase 15 hard.jsonl")
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--workers", type=int, default=4)
    args = p.parse_args()
    cases = records(SOURCES["hard"])
    data = {r["seed"]: r["results"]["warm"] for r in records(args.input)}
    if set(data) != {r["seed"] for r in cases}:
        p.error("Expected the full hard cohort")
    jobs = [(case, data[case["seed"]]) for case in cases]
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        results = list(pool.map(validate, jobs))
    counts = Counter(r["status"] for r in results)
    print(counts)
    write_json(args.output, dict(sha256=fingerprint(args.input), counts=dict(counts), results=results))


if __name__ == "__main__":
    main()
