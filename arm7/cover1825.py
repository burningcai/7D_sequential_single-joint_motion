"""Continuous 1--4 command search with a common traversal and explicit open leaves."""
from itertools import combinations
from time import perf_counter

import numpy as np

from .finite1824 import bounds
from .native_arc175 import NativeArc
from .orders1825 import METHODS, X, U, V, inspect
from .triples1812 import Geometry, PAD, TOLERANCE, candidates, norm

RADII = (.003, .003, .009, .055)
MAX_BOXES, WIDTH = 300_000, .002
TYPES = (("1",), ("1+1",), ("1+1+1", "2+1"), ("2+2", "2+1+1", "1+1+1+1"))


class Counter:
    def __init__(self):
        self.positions = 0

    def check(self):
        self.positions += 1


class Meter(NativeArc):
    def __init__(self, arm):
        super().__init__(arm)
        self.sweeps = 0

    def check(self, q, j, t):
        self.sweeps += 1
        return super().check(q, j, t)


def roots(geo, cells, shape):
    repeats = shape.count("2")
    for ids, box in cells:
        for extra in combinations(ids, repeats):
            counts = tuple(int(j in ids)+int(j in extra) for j in range(len(geo.start)))
            yield counts, ids, box+tuple(tuple(geo.limits[j].tolist()) for j in extra)


def probes_in(geo, axes, boxes):
    probe, error = candidates(geo, axes, boxes)
    # Wide four-axis cells need more than one local linearization. This
    # proposes witnesses only. Failure never modifies the lower bound.
    if axes.shape[1] == 4:
        for _ in range(3):
            p, jac = geo.evaluate(axes, probe)
            gram = jac @ np.swapaxes(jac, 1, 2)+1e-7*np.eye(4)
            dx = np.linalg.solve(gram, jac @ (geo.goal-p)[:, :, None])[:, :, 0]
            trial = np.clip(probe+np.rad2deg(dx), boxes[:, :, 0], boxes[:, :, 1])
            err = norm(geo.evaluate(axes, trial)[0]-geo.goal)
            better = err < error
            probe[better], error[better] = trial[better], err[better]
    if not np.isfinite(probe).all() or not np.isfinite(error).all():
        raise ValueError("Invalid probe")
    return probe


def inspect_roots(arc, geo, method, todo, cap):
    """All methods see the same probes and splits, independent of returned path."""
    stats = dict(roots=len(todo), cells=0, split=0, position=0, collision=0, open=0)
    if len(todo) > cap:
        # Spread a truncated pass across the entire ordered cover.
        stats["open"] = len(todo)-cap
        todo = [todo[i*len(todo)//cap] for i in range(cap)]
    while todo:
        take = min(len(todo), cap-stats["cells"])
        if take == 0:
            stats["open"] += len(todo)
            break
        axes = np.array([a for _, a, _ in todo[:take]])
        k = axes.shape[1]
        boxes = np.array([box[:k] for _, _, box in todo[:take]])
        lower, spans = geo.bounds(axes, boxes)
        if not np.isfinite(lower).all():
            raise ValueError("Invalid endpoint bound")
        keep = lower <= TOLERANCE+PAD
        probes = iter(probes_in(geo, axes[keep], boxes[keep]) if keep.any() else ())
        pending = []
        for i, (counts, _, box) in enumerate(todo[:take]):
            stats["cells"] += 1
            if not keep[i]:
                stats["position"] += 1
                continue
            mid = tuple((a+b)*.5 for a, b in box)
            point = tuple(next(probes).tolist())+mid[k:]
            status, path = inspect(arc, method, counts, box, point)
            if status == V:
                stats["open"] += len(todo)-i-1+len(pending)
                return path, stats
            if status == X:
                stats["collision"] += 1
                continue
            available = [s for s, (a, b) in enumerate(box) if b-a > WIDTH and a < mid[s] < b]
            if not available:
                stats["open"] += 1
                continue
            # Fixed priority, independent of which undecided edge was seen first.
            j = max(available, key=lambda s: spans[i, s] if s < k else
                    .001*(box[s][1]-box[s][0]))
            a, b = box[j]
            for interval in ((a, mid[j]), (mid[j], b)):
                pending.append((counts, todo[i][1], box[:j]+(interval,)+box[j+1:]))
            stats["split"] += 1
        stats["open"] += len(todo)-take
        todo = pending
    return (), stats


def search(arm, method, *, horizon=4):
    if method not in METHODS or horizon not in (1, 2, 3, 4) or arm.meter is not None:
        raise ValueError("Invalid search configuration")
    arc = Meter(arm)
    arm.meter = Counter()
    try:
        return _search(arc, method, horizon)
    finally:
        arm.meter = None


def _search(arc, method, horizon):
    start = perf_counter()
    geo = Geometry(arc.arm)
    if norm(geo.goal-geo.tcp) <= TOLERANCE+PAD:
        raise ValueError("Expected nontrivial position task")
    covers, stages, layers = {}, [], {}
    path = ()
    for k, shapes in enumerate(TYPES[:horizon], 1):
        parts = {}
        complete = True
        for shape in shapes:
            d = len(shape.split("+"))
            if d not in covers:
                masks = list(combinations(range(len(geo.start)), d))
                cover, count, rejected = geo.cover(masks, radius=RADII[d-1], max_boxes=MAX_BOXES)
                if cover is not None and 2*(rejected+len(cover)) != count+len(masks):
                    raise AssertionError("Incomplete position cover")
                covers[d] = cover
            else:
                count = rejected = 0
            if covers[d] is None:
                complete = False
                parts[shape] = dict(visited=count, rejected=rejected, stopped=True)
                continue
            todo = list(roots(geo, covers[d], shape))
            path, stats = inspect_roots(arc, geo, method, todo, 3000 if k < 4 else 192)
            parts[shape] = dict(visited=count, rejected=rejected, **stats)
            if stats["roots"]+stats["split"] != sum(stats[s] for s in
                    ("position", "collision", "open"))+bool(path):
                raise AssertionError("Unaccounted local boxes")
            if path:
                break
            if stats["open"]:
                complete = False
        verdict = V if path else X if complete else U
        layers[k] = verdict
        stages.append(dict(status=verdict.name, parts=parts, sweeps=arc.sweeps,
                           nodes=arc.nodes, checks=arc.arm.meter.positions, queries=arc.queries,
                           uncertain=arc.unknown, ms=1000*(perf_counter()-start)))
        if path:
            break
    lb, ub = bounds(layers, at_goal=False)
    return dict(stages=stages, lower=lb, upper=int(ub) if path else None, path=path)
