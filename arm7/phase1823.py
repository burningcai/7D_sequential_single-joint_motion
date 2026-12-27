"""Post-hoc checks on frozen position records. No online timing or new planning."""
import argparse
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations, permutations, product
import json
from pathlib import Path

import numpy as np

from .audit1822 import DATA, p, read, trace
from .sparse1811 import PAD, TOLERANCE


def words(n):
    axes = range(n)
    direct = {w for k in (1, 2, 3) for w in permutations(axes, k)}
    repeated = {(i, j, i) for i, j in permutations(axes, 2)}
    reduced = {w for k in (1, 2, 3) for w in product(axes, repeat=k)
               if all(a != b for a, b in zip(w, w[1:]))}
    if direct | repeated != reduced or direct & repeated:
        raise ValueError("Word partition is incomplete")
    return dict(direct=len(direct), repeated=len(repeated), total=len(reduced))


def circle_distance(points, tcp, origin, axis):
    """Distance from points to the orbit of tcp, including a zero-radius orbit."""
    radius = np.linalg.norm(np.cross(tcp-origin, axis), axis=-1)
    offset = np.linalg.norm(np.cross(points-origin, axis), axis=-1)
    height = np.sum((points-tcp)*axis, axis=-1)
    return np.hypot(height, offset-radius)


def inverse_pairs(tcp, goal, origins, axes, pairs, depth=24):
    """Move the GOAL around i, measure to the distal circle j. Bound by arc length."""
    if not pairs:
        return 0
    i, j = np.repeat(np.array(pairs), 16, axis=0).T
    theta = np.tile((np.arange(16)+.5)*np.pi/8, len(pairs))
    half = np.pi/16
    u = goal-origins
    tangent = np.cross(axes, u)
    inward = np.cross(axes, tangent)
    speed = np.linalg.norm(tangent, axis=1)
    for _ in range(depth):
        points = goal + np.sin(theta[:, None])*tangent[i] + (1-np.cos(theta[:, None]))*inward[i]
        lower = circle_distance(points, tcp, origins[j], axes[j])-speed[i]*half
        keep = ~(lower > TOLERANCE+PAD)
        if not keep.any():
            return 0
        i, j, theta = i[keep], j[keep], theta[keep]
        if len(i) > 65536:
            break
        half /= 2
        i, j = np.tile(i, 2), np.tile(j, 2)
        theta = np.concatenate([theta-half, theta+half])
    return len(set(zip(i, j)))


def inspect(job):
    item, a, row, block = job
    native = p.phase1819
    arm = native.placed(item["robot"], item["scene"])
    arc = native.NativeArc(arm)
    tcp, goal = arm.tcp, arm.goal
    axes, origins = arm.data.xaxis, arm.data.xanchor
    n = len(axes)
    if arm.data.ncon or not np.linalg.norm(tcp-goal) > TOLERANCE+PAD:
        raise ValueError("Invalid initial state")
    masks = block[0]["possible_small_masks"]
    kept = {tuple(j-1 for j in m) for m in masks}
    universe = {w for k in (1, 2) for w in combinations(range(n), k)}
    if (len(kept) != len(masks) or not kept <= universe
            or any(r["possible_small_masks"] != masks for r in block)
            or min(map(len, kept), default=3) != row["geometric"]):
        raise ValueError("Inconsistent mask records")
    excluded = sorted(universe-kept)
    singles = [m[0] for m in excluded if len(m) == 1]
    pairs = [m for m in excluded if len(m) == 2]
    if not np.all(circle_distance(goal, tcp, origins[singles], axes[singles]) > TOLERANCE+PAD):
        raise ValueError(f"Single-axis exclusion not confirmed: {row['seed']}")
    if inverse_pairs(tcp, goal, origins, axes, pairs):
        raise ValueError(f"Pair exclusion not confirmed: {row['seed']}")
    method = row["witness_method"]
    repeated_witness = False
    if method is not None:
        v = (a["witness"] if method == "offline" else
             next(r for r in block if r["repeat"] == row["witness_repeat"])["results"][method])
        result = native.validate(item, method, arc, native.native_model(item["robot"], item["scene"]),
                                 dict(target=v["target"]), v["path"])
        path = result["path"]
        q = list(item["scene"]["angles"])
        for j, t in path:
            if not 1 <= j <= n or q[j-1] == t or not arm.limits[j-1, 0] <= t <= arm.limits[j-1, 1]:
                raise ValueError("Invalid command")
            q[j-1] = t
        if len(path) != row["upper"] or not result["audit"]["error_mm"] <= 1:
            raise ValueError("Witness mismatch")
        repeated_witness = len({j for j, _ in path}) < len(path)
    counts = Counter(scenes=1, singles=len(singles), pairs=len(pairs), retained=len(kept),
                     replayed=int(method is not None), continuous_below_geometric=int(
                         row["continuous"] < row["geometric"]), tight=int(row["tight"]),
                     tight_repeated_witness=int(row["tight"] and repeated_witness))
    repeated = a["search"]["stages"].get("3", {}).get("repeated", [])
    counts["scenes_with_repeat_roots"] = int(bool(repeated))
    counts["added_with_repeat_roots"] = 0
    if row["tight"] and repeated_witness:
        counts[f"tight_repeated_{row['upper']}"] += 1
        pool = [v for r in block for v in r["results"].values() if p.won(v)]
        if a["witness"] is not None:
            pool.append(a["witness"])
        if any(len({j for j, _ in v["path"]}) == len(v["path"]) == row["upper"] for v in pool):
            counts["tight_repeated_with_distinct_alternative"] += 1
    if row["tight"] and not row["geometric_tight"]:
        counts[f"added_{row['upper']}"] += 1
        layers = [a["search"]["stages"][str(k)] for k in range(1, row["upper"])]
        parts = layers + layers[-1].get("repeated", [])
        if any(b["blocked"] for b in parts):
            counts["added_with_order_cuts"] += 1
        elif any(b["contact"] for b in parts):
            counts["added_with_contact_only"] += 1
        else:
            counts["added_geometry_only"] += 1
        if layers[-1].get("repeated"):
            counts["added_with_repeat_roots"] += 1
    return counts


def run(workers):
    digest = p.verify()
    items, batches, audits = read(DATA)
    rows = list(trace(items, batches, audits))
    jobs = [(item, a, row, [batch[i] for batch in batches])
            for (i, item), a, row in zip(((i, s) for i, s in enumerate(items)
                                          if s["group"] == "position"), audits, rows, strict=True)]
    totals = Counter()
    with ProcessPoolExecutor(max_workers=workers) as pool:
        for result in pool.map(inspect, jobs):
            totals.update(result)
    return dict(lock=digest, words={str(n): words(n) for n in (6, 7)}, checks=dict(totals))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--workers", type=int, default=4)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = json.dumps(run(args.workers), indent=2, sort_keys=True)+"\n"
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            f.write(report)
    print(report, end="")
