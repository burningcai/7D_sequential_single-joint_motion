"""Freeze disjoint position-reaching and direct-order-blocked development cases."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit12 import freeze
from .controller import Collision
from .ik import IKSolver
from .intervals import ArcChecker
from .robots17 import NAMES, robot_scene
from .scene import random_obstacles

DATA = Path("examples/phase17")
RESOLUTION = 1e-5
COUNTS = {"position": 64, "blocked": 24}


def sample(scene, seed):
    rng = np.random.default_rng(seed)
    arm = scene.arm
    lo, hi = arm.limits.T
    for _ in range(1000):
        start, end = (rng.uniform(np.maximum(lo, arm.home-width), np.minimum(hi, arm.home+width))
                      for width in (25, 65))
        try:
            arm.reset(start)
            a = arm.tcp
            arm.reset(end)
            b = arm.tcp
            if np.linalg.norm(a-b) < .25:
                continue
            obstacles = random_obstacles(rng, 4, a, b)
            if not obstacles:
                continue
            scene.place(end, b, obstacles)
            scene.place(start, b, obstacles)
        except Collision:
            continue
        return dict(angles=start.tolist(), goal=b.tolist(), obstacles=obstacles), end
    raise RuntimeError(f"No valid scene for {seed}")


def generate(name, group, count):
    scene = robot_scene(name)
    arc = ArcChecker(scene, resolution=RESOLUTION)
    ik = IKSolver(scene.arm, edge_check=arc.can_execute_from)
    first = 21000000 + 100000*NAMES.index(name) + 50000*list(COUNTS).index(group)
    rows = []
    for seed in range(first, first+50000):
        layout, end = sample(scene, seed)
        item = dict(seed=seed, robot=name, group=group, scene=layout)
        if group == "blocked":
            before = arc.unknown
            if ik.order(end) is not None or arc.unknown != before:
                continue
            item["fixed_target"] = end.tolist()
        rows.append(item)
        if len(rows) == count:
            return rows
    raise RuntimeError("Insufficient scenarios in reserved seed range")


def build(name):
    rows = []
    for group, count in COUNTS.items():
        rows.extend(generate(name, group, count))
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        rows = [row for batch in pool.map(build, NAMES) for row in batch]
    freeze(args.output, rows)
