"""Generate development stress cases with sampled feasible witness paths."""
import argparse
from pathlib import Path

import numpy as np

from .audit12 import Verifier, fingerprint, freeze, write_json
from .controller import Collision
from .env import HOME
from .scene import make_arm


def obstacles(rng, mid, narrow):
    objects = []
    bounds = []
    if narrow:
        half = .023 + rng.uniform(.003, .012)
        for sign in (-1, 1):
            p = mid + [0., 0., sign*(half+.04)]
            size = [.025, .04, .04]
            objects.append(dict(kind="box", center=p.tolist(), size=size))
            bounds.append((p, np.linalg.norm(size)))
    for _ in range(100):
        r = rng.uniform(.06, .09) if narrow else rng.uniform(.10, .12)
        p = mid + rng.uniform(-.26, .26, 3)
        if p[2] < r+.01 or np.linalg.norm(p) > 1.15:
            continue
        if any(np.linalg.norm(p-pos) <= r+radius for pos, radius in bounds):
            continue
        objects.append(dict(kind="sphere", center=p.tolist(), size=[r]))
        bounds.append((p, r))
        if len(objects) == 4:
            return objects
    return None


def cases(seed, count, narrow):
    arm, verifier = make_arm(), Verifier()
    for s in range(seed, seed+count):
        rng = np.random.default_rng(s)
        for _ in range(500):
            start = HOME + rng.uniform(-10, 10, 7)
            start[0] = rng.uniform(-40, -20)
            end = start + rng.uniform(-18, 18, 7)
            end[0] = rng.uniform(20, 40)
            order = rng.permutation(7)
            mid = start.copy()
            for j in order:
                if j == 0:
                    break
                mid[j] = end[j]
            mid[0] = 0.
            path = [[int(j)+1, float(end[j])] for j in order]
            try:
                arm.reset(mid)
                if arm.tcp[2] < .14 or arm.tcp[0] < .5:
                    continue
                objects = obstacles(rng, arm.tcp, narrow)
                if not objects:
                    continue
                arm.reset(end)
                layout = dict(angles=start.tolist(), goal=arm.tcp.tolist(), obstacles=objects)
                if not verifier.replay(layout, path, .09, clearance=False)["success"]:
                    continue
                audit = verifier.replay(layout, path)
                if audit["success"]:
                    yield dict(seed=s, scene=layout, witness=path,
                               witness_gap_mm=audit["clearance_mm"])
                    break
            except Collision:
                continue
        else:
            raise RuntimeError(f"No feasible witness for {s}")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--count", type=int, default=16)
    args = p.parse_args()
    info = {}
    for name, seed in (("narrow", 15000000), ("dense", 16000000)):
        path = args.output/(name+".jsonl")
        freeze(path, list(cases(seed, args.count, name == "narrow")))
        info[name] = dict(seed=seed, count=args.count, sha256=fingerprint(path))
    write_json(args.output/"challenges.json", info)


if __name__ == "__main__":
    main()
