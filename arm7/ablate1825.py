"""Companion experiment. The original Phase 18.25 modules stay frozen."""
from itertools import combinations
from time import perf_counter

import numpy as np

from .cover1825 import (Counter, Meter, MAX_BOXES, RADII, TYPES, WIDTH, inspect_roots,
                        probes_in, roots)
from .finite1824 import Cell, bounds, slots
from .orders1825 import U, V, X, memo
from .triples1812 import Geometry, PAD, TOLERANCE, dot, norm
from .wordbb1825 import branch, strings

VARIANTS = ("full", "no_repeat", "no_chord", "no_projection", "no_box_collision", "generic_bb")


class AblatedGeometry(Geometry):
    def __init__(self, arm, variant):
        super().__init__(arm)
        self.variant = variant

    def bounds(self, axes, boxes):
        if self.variant not in ("no_chord", "no_projection"):
            return super().bounds(axes, boxes)
        h = np.deg2rad(boxes[:, :, 1]-boxes[:, :, 0])*.5
        p, jac = self.evaluate(axes, boxes.mean(axis=2))
        delta = self.goal-p
        radius = norm(jac)
        spans = 2*np.sin(h*.5)*radius
        if self.variant == "no_projection":
            return norm(delta)-spans.sum(axis=1), spans
        # Retain the projected Taylor enclosure, including its remainder.
        lower = np.zeros(len(p))
        rest = ((np.cumsum(h, axis=1)-h*.5)*h*radius).sum(axis=1)
        normals = [delta, *(np.cross(jac[:, a], jac[:, b])
                             for a, b in combinations(range(axes.shape[1]), 2))]
        for normal in normals:
            length = norm(normal)
            gap = np.abs(dot(delta, normal))-(np.abs(dot(jac, normal[:, None, :]))*h).sum(axis=1)
            projected = np.divide(gap, length, out=np.full_like(gap, -np.inf), where=length > 1e-13)
            lower = np.maximum(lower, projected-rest)
        return lower, spans


def witness_only(arc, counts, box, point):
    """Without box cuts, a failed probe can only give UNKNOWN."""
    cell = Cell(tuple(arc.arm.degrees.tolist()), slots(counts), box, point)
    arc.d.qpos[:] = np.deg2rad(cell.pose(counts))
    arc.arm.check_position(arc.d)
    if arc.d.ncon or norm(arc.d.site("tcp").xpos-arc.arm.goal) > TOLERANCE:
        return ()

    def edge(r, j):
        q = cell.pose(r)
        dest = point[cell.target_slot(r, j)]
        return V if dest != q[j] and arc.check(np.deg2rad(q), j+1, dest).free else U

    verdict, word = memo(counts, edge, V)
    if verdict != V:
        return ()
    used = [0]*len(counts)
    path = []
    for j in word:
        path.append((j+1, point[cell.indices[j][used[j]]]))
        used[j] += 1
    return tuple(path)


def unpruned(arc, geo, todo, cap):
    """Same breadth-first cell order and split rule, without collision exclusions."""
    stats = dict(roots=len(todo), cells=0, split=0, position=0, collision=0, open=0)
    while todo:
        left = cap-stats["cells"]
        if left == 0:
            stats["open"] += len(todo)
            break
        if len(todo) > left:
            stats["open"] += len(todo)-left
            if not stats["cells"]:
                todo = [todo[i*len(todo)//left] for i in range(left)]
            else:
                todo = todo[:left]
        axes = np.array([ids for _, ids, _ in todo])
        d = axes.shape[1]
        boxes = np.array([box[:d] for _, _, box in todo])
        lower, spans = geo.bounds(axes, boxes)
        if not np.isfinite(lower).all():
            raise ValueError("Nonfinite bound")
        keep = lower <= TOLERANCE+PAD
        probes = iter(probes_in(geo, axes[keep], boxes[keep]) if keep.any() else ())
        children = []
        for i, (counts, ids, box) in enumerate(todo):
            stats["cells"] += 1
            if not keep[i]:
                stats["position"] += 1
                continue
            mid = tuple((a+b)*.5 for a, b in box)
            path = witness_only(arc, counts, box, tuple(next(probes).tolist())+mid[d:])
            if path:
                stats["open"] += len(todo)-i-1+len(children)
                return path, stats
            eligible = [s for s, (a, b) in enumerate(box) if b-a > WIDTH and a < mid[s] < b]
            if not eligible:
                stats["open"] += 1
                continue
            j = max(eligible, key=lambda s: spans[i, s] if s < d else .001*(box[s][1]-box[s][0]))
            a, b = box[j]
            for part in ((a, mid[j]), (mid[j], b)):
                children.append((counts, ids, box[:j]+(part,)+box[j+1:]))
            stats["split"] += 1
        todo = children
    return (), stats


def grouped(arc, geo, covers, shape, cap, limit):
    d = len(shape.split("+"))
    visited = rejected = 0
    if d not in covers:
        masks = list(combinations(range(len(geo.start)), d))
        cover, visited, rejected = geo.cover(masks, radius=RADII[d-1], max_boxes=limit)
        if cover is not None and 2*(rejected+len(cover)) != visited+len(masks):
            raise AssertionError("Incomplete cover")
        covers[d] = cover
    if covers[d] is None:
        return (), dict(stopped=True, visited=visited, rejected=rejected)
    todo = list(roots(geo, covers[d], shape))
    if geo.variant == "no_repeat" and "2" in shape:
        path = ()
        part = dict(roots=len(todo), open=len(todo), skipped=len(todo), cells=0,
                    collision=0, split=0, position=0)
    elif geo.variant == "no_box_collision":
        path, part = unpruned(arc, geo, todo, cap)
    else:
        path, part = inspect_roots(arc, geo, "memo", todo, cap)
    if part["roots"]+part["split"] != part["position"]+part["collision"]+part["open"]+bool(path):
        raise AssertionError("Lost local regions")
    return path, dict(visited=visited, rejected=rejected, **part)


def run_search(arm, variant, *, limit=MAX_BOXES, caps=(3000, 192)):
    if variant not in VARIANTS or arm.meter is not None or min(limit, *caps) < 1:
        raise ValueError("Invalid search configuration")
    arc = Meter(arm)
    arm.meter = Counter()
    try:
        start = perf_counter()
        geo = AblatedGeometry(arm, variant)
        if norm(geo.goal-geo.tcp) <= TOLERANCE+PAD:
            raise ValueError("Trivial start")
        covers, stages, verdicts = {}, [], {}
        for k, shapes in enumerate(TYPES, 1):
            cap = caps[int(k == 4)]
            parts = {}
            if variant == "generic_bb":
                pools = strings(len(geo.start), k)
                remaining = limit
                weight = sum(map(len, pools.values()))
            for shape in shapes:
                if variant == "generic_bb":
                    entries = pools[shape]
                    share = remaining*len(entries)//weight
                    path, s = branch(arc, geo, entries, share, cap)
                    remaining -= s["visited"]
                    weight -= len(entries)
                else:
                    path, s = grouped(arc, geo, covers, shape, cap, limit)
                parts[shape] = s
                if path:
                    break
            unclosed = any(p.get("stopped") or p["open"] for p in parts.values())
            verdicts[k] = V if path else U if unclosed else X
            stages.append(dict(status=verdicts[k].name, parts=parts, sweeps=arc.sweeps,
                               nodes=arc.nodes, checks=arm.meter.positions, queries=arc.queries,
                               uncertain=arc.unknown, ms=1000*(perf_counter()-start)))
            if path:
                break
        lb, ub = bounds(verdicts, at_goal=False)
        return dict(lower=lb, upper=int(ub) if path else None, stages=stages, path=path)
    finally:
        arm.meter = None
