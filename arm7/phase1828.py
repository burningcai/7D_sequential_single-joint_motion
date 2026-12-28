"""Retrospective endpoint-support versus command count for the strict certificates."""
import argparse
import gzip
from hashlib import sha256
from itertools import combinations, permutations
import json
from pathlib import Path

import numpy as np

from .verify1827 import ROOT, SEEDS, SOURCE, Solids, native_model, read_cases, verify


def geometric_leaves(tree):
    """Fail closed. Even a valid collision leaf cannot rule out an IK endpoint."""
    if tree == ["P"]:
        return 1
    if type(tree) is not list or len(tree) != 3 or type(tree[0]) is not int:
        raise ValueError("Support exclusion must use position alone")
    return geometric_leaves(tree[1])+geometric_leaves(tree[2])


def support_proof(n, trees, d):
    roots = [ids for k in range(1, 5) for ids in combinations(range(n), k)]
    if len(roots) != len(trees) or not 1 <= d <= 5:
        raise ValueError("Incomplete support domain")
    return [dict(size=k, roots=sum(len(ids) == k for ids in roots),
                 leaves=sum(geometric_leaves(tree) for ids, tree in zip(roots, trees, strict=True)
                            if len(ids) == k)) for k in range(1, d)]


def direct_example(world, start, target, order):
    """One actual penetration sample per direct order. Never infer free from samples."""
    q = start.copy()
    for j in order:
        source = q[j]
        for fraction in np.linspace(0., 1., 101)[1:]:
            q[j] = source+(target[j]-source)*fraction
            world.place(q)
            for hit in world.d.contact:
                if hit.dist < -world.guard:
                    a, b = sorted(map(int, hit.geom), key=lambda g: -len(world.links[g]))
                    bounds = [(x, x) for x in q]
                    try:
                        overlap = world.penetration(bounds, a, b, hit.pos.tolist())
                    except ValueError:
                        continue
                    return dict(order=[i+1 for i in order], joint=j+1, angle_deg=float(q[j]),
                                pair=[a, b], overlap_bound_m=overlap)
        q[j] = target[j]
    raise ValueError("No direct obstruction sample found. Do not infer feasibility.")


def analyze(item):
    seed = item["seed"]
    raw = gzip.decompress((ROOT/"strict"/f"{seed}.json.gz").read_bytes())
    packet = json.loads(raw)
    result = verify(item, packet)
    n = result["lower_bound"]
    if n != result["upper_bound"]:
        raise ValueError("Open command interval")
    start = item["scene"]["angles"]
    target = start.copy()
    for axis, angle in packet["path"]:
        target[axis-1] = angle
    support = [i for i, (x, y) in enumerate(zip(start, target, strict=True)) if x != y]
    if any(abs(start[j]-target[j]) < 1e-8 for j in support):
        raise ValueError("Near-zero final change")
    d = len(support)
    proof = support_proof(len(start), packet["trees"], d)
    world = Solids(native_model(item["robot"], item["scene"], controller=True), result["guard_m"])
    samples = [direct_example(world, start, target, order) for order in permutations(support)]
    return dict(seed=seed, robot=item["robot"], strict_sha256=sha256(raw).hexdigest(),
                order=[j for j, _ in packet["path"]], changed_axes=[j+1 for j in support],
                endpoint_min=d, command_min=n, gap=n-d, smaller_supports=proof,
                direct_order_contacts=samples)


def run():
    cases = read_cases()
    return dict(scene_archive_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                rows=[analyze(cases[seed]) for seed in SEEDS])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    result = run()
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            json.dump(result, f, indent=2, allow_nan=False)
            f.write("\n")
    for r in result["rows"]:
        print(r["seed"], r["endpoint_min"], r["command_min"], len(r["direct_order_contacts"]))
