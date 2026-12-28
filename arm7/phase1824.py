"""Count reduced orders and replay frozen witnesses on finite progress graphs."""
import argparse
from collections import Counter, defaultdict
from functools import cache
import json
from math import comb
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit1822 import DATA, read, trace
from .audit175 import check_path
from .finite1824 import Cell, Status, bounds, classify, groups, parameterize, search_layer, size, slots
from .ik import TOLERANCE
from .native_arc175 import NativeArc
from .sets175 import placed
from .triples1812 import Orders


@cache
def _count(shape, last):
    if not any(shape):
        return 1
    return sum(_count(shape[:i]+(m-1,)+shape[i+1:], i)
               for i, m in enumerate(shape) if m and i != last)


def layer_size(n, k):
    """Group counts by multiplicity type. A grid is counted once per root."""
    types = defaultdict(Counter)
    for counts in groups(n, k):
        shape = tuple(sorted(filter(bool, counts), reverse=True))
        v, e = size(shape)
        types["+".join(map(str, shape)) or "empty"].update(
            groups=1, words=_count(shape, -1), vertices=v, edges=e)
    total = sum(types.values(), Counter())
    if total["words"] != (n*(n-1)**(k-1) if k else 1):
        raise ValueError("Multiplicity partition mismatch")
    if total["vertices"] > comb(2*n+k-1, k) or (k and total["edges"] > n*comb(2*n+k-2, k-1)):
        raise ValueError("Impossible grid size")
    fields = ("groups", "words", "vertices", "edges")
    return dict(total={key: total[key] for key in fields},
                shapes={name: dict(row) for name, row in sorted(types.items())})


def _forbidden(x_lo, x_hi, y_lo, y_hi):
    # Each inequality proves the whole rectangle violates one gate.
    return ((y_lo > .25 and x_hi < .75) or (x_lo > 1.25 and y_hi < .75)
            or (y_lo > 1.25 and x_hi < 1.5))


def staircase_endpoint(cell, end):
    if any(hi < 1.5-1/16 or lo > 1.5+1/16 for lo, hi in cell.intervals(end)):
        return Status.EXCLUDED
    x, y = cell.pose(end)
    if not _forbidden(x, x, y, y) and (x-1.5)**2+(y-1.5)**2 <= (1/16)**2:
        return Status.VERIFIED
    return Status.UNKNOWN


def staircase(max_boxes=5000):
    """Analytic two-coordinate example, independent of robot and archived witnesses."""
    def sweep(cell, r, j):
        after = list(r)
        after[j] += 1
        for progress in (r, after):
            (a, b), (c, d) = cell.intervals(progress)
            if _forbidden(a, b, c, d):
                return Status.EXCLUDED
        # Along one coordinate, each forbidden gate is a half-line or constant.
        # If both ends pass all gates, so does every intermediate point.
        for progress in (r, after):
            x, y = cell.pose(progress)
            if _forbidden(x, x, y, y):
                return Status.UNKNOWN
        return Status.VERIFIED

    results = {k: search_layer((0., 0.), ((0., 2.),)*2, k, staircase_endpoint, sweep,
                               max_boxes=max_boxes, min_width=.125) for k in range(1, 5)}
    interval = bounds({k: v.status for k, v in results.items()}, at_goal=False)
    return dict(interval=interval, layers=[dict(status=v.status.name, boxes=v.visited,
                                                path=v.path) for v in results.values()])


def replay(item, path):
    """Singleton cell only. Compare the shared graph with direct replay."""
    arm = placed(item["robot"], item["scene"])
    arc = NativeArc(arm)
    start = tuple(arm.degrees.tolist())
    counts, point = parameterize(len(start), path)
    cell = Cell(start, slots(counts), tuple((a, a) for a in point), point)
    initial = check_path(arc, path)
    if initial["status"] != "free" or not np.allclose(
            initial["endpoint"], cell.pose(counts), rtol=0., atol=1e-9):
        raise ValueError("Archived path or parameterization mismatch")
    d = mj.MjData(arm.model)
    d.mocap_pos[:] = arm.data.mocap_pos
    d.mocap_quat[:] = arm.data.mocap_quat

    def endpoint(c, end):
        d.qpos[:] = np.deg2rad(c.pose(end))
        mj.mj_fwdPosition(arm.model, d)
        if d.ncon or not np.linalg.norm(d.site("tcp").xpos-arm.goal) <= TOLERANCE:
            raise ValueError("Invalid endpoint")
        return Status.VERIFIED

    def sweep(c, r, j):
        dest = c.point[c.target_slot(r, j)]
        hit = arc.check(np.deg2rad(c.pose(r)), j+1, dest)
        if hit.free:
            return Status.VERIFIED
        if hit.status in ("contact", "blocked"):
            return Status.EXCLUDED  # valid here only because the box is a singleton
        return Status.UNKNOWN

    status, actual = classify(cell, endpoint, sweep)
    if (status is not Status.VERIFIED or parameterize(len(start), actual) != (counts, point)
            or check_path(arc, actual)["status"] != "free"):
        raise ValueError("Graph lost a feasible ordering")
    if len(path) <= 3:
        active = tuple(j for j, m in enumerate(counts) if m)
        repeat = next((j for j, m in enumerate(counts) if m == 2), None)
        if Orders(arc, active, repeat).probe(point, cell.box)[0] != "free":
            raise ValueError("Three-command reference disagrees")
    return counts, point


def summary():
    items, batches, audits = read(DATA)
    indices = {item["seed"]: i for i, item in enumerate(items)}
    shapes = Counter()
    example = None
    for r, audit in zip(trace(items, batches, audits), audits, strict=True):
        if not r["tight"]:
            continue
        i = indices[r["seed"]]
        v = (audit["witness"] if r["witness_method"] == "offline" else
             batches[r["witness_repeat"]-1][i]["results"][r["witness_method"]])
        counts, point = replay(items[i], v["path"])
        shapes["+".join(map(str, sorted(filter(bool, counts), reverse=True)))] += 1
        if r["seed"] == 37000012:
            example = dict(seed=r["seed"], counts=counts, parameters_deg=point,
                           commands=v["path"], error_mm=v["audit"]["error_mm"])
    if example is None:
        raise ValueError("Missing example")
    return dict(grids={str(n): {str(k): layer_size(n, k) for k in range(1, 9)}
                       for n in (6, 7)},
                singleton_replays=dict(shapes), example=example, staircase=staircase())


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = summary()
    if args.output:
        args.output.parent.mkdir(parents=True, exist_ok=True)
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            json.dump(report, f, indent=2, sort_keys=True)
            f.write("\n")
    print("7 axes, 4 commands:", report["grids"]["7"]["4"])
    print("Singleton replays:", report["singleton_replays"])
    print("Two-coordinate example:", report["staircase"])
