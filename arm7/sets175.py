"""Native geometry development sets, independent of the Phase 17 capsule filters."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np

from .audit12 import freeze
from .controller import Arm
from .ik import IKSolver
from .native17 import native_model
from .native_arc175 import NativeArc
from .robots17 import ROBOTS
from .sets17 import sample

DATA = Path("examples/phase175")
COUNTS = {"position": 64, "blocked": 24}


def placed(name, layout, fixed=None):
    model = native_model(name, layout, controller=True)
    arm = Arm(model=model, home=layout["angles"])
    if fixed is not None:
        arm.reset(fixed)
        if np.linalg.norm(arm.tcp-layout["goal"]) > .001:
            raise ValueError("Invalid fixed endpoint")
    arm.reset(goal=layout["goal"])
    return arm


class Sampler:
    """Reuse Phase 17's random draws, but reject contacts in the source models."""

    def __init__(self, name):
        self.name = name
        model = native_model(name, dict(goal=[0., 0., 0.], obstacles=[]), controller=True)
        self.arm = Arm(model=model, home=np.rad2deg(model.key("home").qpos))
        self.objects = None

    def place(self, angles, goal, objects):
        if self.objects is not objects:
            self.loaded = placed(self.name, dict(angles=angles, goal=goal, obstacles=objects))
            self.objects = objects
        else:
            self.loaded.reset(angles, goal)


def generate(name, group, count, *, base=22000000):
    sampler = Sampler(name)
    first = base + 100000*list(ROBOTS).index(name) + 50000*list(COUNTS).index(group)
    rows = []
    for seed in range(first, first+50000):
        layout, end = sample(sampler, seed)
        item = dict(seed=seed, robot=name, group=group, scene=layout)
        if group == "blocked":
            arc = NativeArc(sampler.loaded)
            ik = IKSolver(arc.arm, edge_check=arc.can_execute_from)
            if ik.order(end) is not None or arc.unknown:
                continue
            item["fixed_target"] = end.tolist()
        rows.append(item)
        if len(rows) == count:
            return rows
    raise RuntimeError("Insufficient native scenarios")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with ProcessPoolExecutor(max_workers=4) as pool:
        tasks = [pool.submit(generate, n, g, c) for n in ROBOTS for g, c in COUNTS.items()]
        freeze(args.output, [r for task in tasks for r in task.result()])
