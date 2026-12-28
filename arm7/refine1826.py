"""Fourth-layer coverage with collision-directed bisection. Units are degrees."""
from itertools import combinations
from time import perf_counter

import numpy as np

from .boxes187 import at, interval, obstructed
from .cover1825 import (Counter, MAX_BOXES, Meter, RADII, TYPES, WIDTH, probes_in, roots)
from .finite1824 import Cell, bounds, slots
from .orders1825 import X, U, V, memo
from .triples1812 import Geometry, Orders, PAD, TOLERANCE, norm

PREVIEW = 192
PROBE_LIMIT = 512


def priorities(pose, j, dest, box, hit):
    """Heuristic split coordinates only. Never an exclusion predicate.

    A contact angle inside all sweeps requires no motion uncertainty on
    the swept axis at that angle. Try tightening the other axes first.
    """
    a, b = sorted((interval(pose[j], box), interval(dest, box)))
    if hit.status in ("contact", "blocked") and a[1] <= hit.angle <= b[0]:
        return {s for h, s in enumerate(pose) if h != j and isinstance(s, int)}
    return {s for s in (*pose, dest) if isinstance(s, int)}


def inspect(order, counts, box, point):
    cell = Cell(order.start, slots(counts), box, point)
    end = cell.pose(counts)
    active = [(j, box[chain[-1]]) for j, chain in enumerate(cell.indices) if chain]
    if obstructed(order.arc, end, active):
        return X, (), set()
    data = order.arc.d
    goal = V if not data.ncon and norm(data.site("tcp").xpos-order.arm.goal) <= TOLERANCE else U
    relevant = set()

    def edge(r, j):
        pose = tuple(s[t-1] if t else v for s, t, v in zip(cell.indices, r, cell.start))
        dest = cell.target_slot(r, j)
        a, b = interval(pose[j], box), box[dest]
        if a[0] == a[1] == b[0] == b[1]:
            return X
        result = order.edge(pose, j, dest, point, box)
        if result is None:
            return X
        if result:
            hit = order.cache[cell.pose(r), j, point[dest]]
            relevant.update(priorities(pose, j, dest, box, hit))
            return U
        if at(pose[j], point) == point[dest]:
            return U
        return V

    verdict, word = memo(counts, edge, goal)
    used = [0]*len(counts)
    path = []
    for j in word:
        path.append((j+1, point[cell.indices[j][used[j]]]))
        used[j] += 1
    return verdict, tuple(path), relevant


def boundary_probes(geo, axes, box, point):
    """Push each final coordinate toward both sides of the tolerance ball.

    For a full-rank 3-axis Jacobian, a row of its inverse is the direction
    of TCP displacement that increases the associated angle most rapidly.
    Proposals outside the box are skipped. Only verified paths are used.
    """
    ids = np.array([axes])
    p, jac = geo.evaluate(ids, np.array([point[:3]]))
    if norm(geo.goal-p[0]) > TOLERANCE*.25:
        return
    inverse = np.linalg.pinv(jac[0].T, rcond=1e-10)
    for row in inverse:
        length = norm(row)
        if length < 1e-12:
            continue
        for fraction in (.95, -.95, .5, -.5, .99, -.99):
            delta = geo.goal-p[0]+(fraction*TOLERANCE/length)*row
            trial = point[:3]+np.rad2deg(inverse @ delta)
            if all(a <= x <= b for x, (a, b) in zip(trial, box[:3])):
                yield tuple(trial.tolist())+point[3:]


def refine(arc, geo, work, cap, *, guided=True, boundary=True):
    """Account for every root, including any unfinished tail of a batch."""
    stats = dict(roots=len(work), cells=0, split=0, position=0, collision=0, open=0,
                 guided=0, probes=0, boundary_hit=False, frontier=len(work))
    if len(work) > PREVIEW and len(work[0][2]) == 4:
        # Reorder, never subsample. Check a spread of roots before the rest.
        first = [i*len(work)//PREVIEW for i in range(PREVIEW)]
        chosen = set(first)
        work = [work[i] for i in first]+[v for i, v in enumerate(work) if i not in chosen]
    checkers = {}
    while work:
        take = min(len(work), cap-stats["cells"])
        if not take:
            stats["open"] += len(work)
            break
        ids = np.asarray([a for _, a, _ in work[:take]])
        d = ids.shape[1]
        boxes = np.asarray([box[:d] for _, _, box in work[:take]])
        lower, spans = geo.bounds(ids, boxes)
        if not np.isfinite(lower).all():
            raise ValueError("Nonfinite position bound")
        keep = lower <= TOLERANCE+PAD
        probes = iter(probes_in(geo, ids[keep], boxes[keep]) if keep.any() else ())
        pending = []
        for i, (counts, axes, box) in enumerate(work[:take]):
            stats["cells"] += 1
            if not keep[i]:
                stats["position"] += 1
                continue
            center = tuple((a+b)*.5 for a, b in box)
            point = tuple(next(probes).tolist())+center[d:]
            if counts not in checkers:
                checkers[counts] = Orders(arc, axes)
            checker = checkers[counts]
            # Limit cache lifetime and keep each parameterization isolated.
            if len(checker.cache)+len(checker.verdicts) > 4096:
                checker.cache.clear()
                checker.verdicts.clear()
            verdict, path, relevant = inspect(checker, counts, box, point)
            if (boundary and verdict == U and d == 3 and len(point) == 4
                    and stats["probes"] < PROBE_LIMIT):
                for trial in boundary_probes(geo, axes, box, point):
                    if stats["probes"] >= PROBE_LIMIT:
                        break
                    stats["probes"] += 1
                    result, witness, _ = inspect(checker, counts, box, trial)
                    if result == V:
                        verdict, path = V, witness
                        stats["boundary_hit"] = True
                        break
            if verdict == V:
                stats["open"] += len(work)-i-1+len(pending)
                return path, stats
            if verdict == X:
                stats["collision"] += 1
                continue
            available = [s for s, (a, b) in enumerate(box) if b-a > WIDTH and a < center[s] < b]
            if not available:
                stats["open"] += 1
                continue
            priority = [s for s in available if s in relevant]
            if guided and priority:
                j = max(priority, key=lambda s: box[s][1]-box[s][0])
                stats["guided"] += 1
            elif guided and not relevant and any(s < d for s in available):
                j = max((s for s in available if s < d), key=lambda s: spans[i, s])
            else:
                j = max(available, key=lambda s: spans[i, s] if s < d else
                        .001*(box[s][1]-box[s][0]))
            lo, hi = box[j]
            for part in ((lo, center[j]), (center[j], hi)):
                pending.append((counts, axes, box[:j]+(part,)+box[j+1:]))
            stats["split"] += 1
        stats["open"] += len(work)-take
        work = pending
        stats["frontier"] = max(stats["frontier"], len(work))
    return (), stats


def solve(arm, *, horizon=4, limit=MAX_BOXES, cap=12000, guided=True, boundary=True):
    """Compute a lower bound from the continuous closed prefix alone."""
    if (arm.meter is not None or horizon not in (1, 2, 3, 4) or
            any(type(v) is not int or v < 1 for v in (limit, cap))):
        raise ValueError("Invalid configuration")
    arc = Meter(arm)
    arm.meter = Counter()
    try:
        started = perf_counter()
        geo = Geometry(arm)
        if norm(geo.goal-geo.tcp) <= TOLERANCE+PAD:
            raise ValueError("Expected nontrivial position task")
        covers, stages, layers = {}, [], {}
        for k, shapes in enumerate(TYPES[:horizon], 1):
            parts = {}
            path = ()
            queue = list(shapes)
            while queue:
                shape = queue.pop(0)
                d = len(shape.split("+"))
                visited = rejected = 0
                if d not in covers:
                    masks = list(combinations(range(len(geo.start)), d))
                    cover, visited, rejected = geo.cover(masks, radius=RADII[d-1], max_boxes=limit)
                    if cover is not None and 2*(len(cover)+rejected) != visited+len(masks):
                        raise AssertionError("Missing position leaves")
                    covers[d] = cover
                if covers[d] is None:
                    parts[shape] = dict(stopped=True, visited=visited, rejected=rejected)
                    continue
                work = list(roots(geo, covers[d], shape))
                # Avoid starving the direct 4-axis group behind a hard detour.
                # If it too fails, restart the repeated group on its full domain.
                preview = k == 4 and d == 3 and shape not in parts and cap > PREVIEW
                path, part = refine(arc, geo, work, PREVIEW if preview else cap,
                                    guided=guided, boundary=boundary)
                if (part["roots"]+part["split"] != part["position"]+part["collision"]+
                        part["open"]+bool(path)):
                    raise AssertionError("Incomplete local coverage")
                if preview and part["open"] and not path:
                    queue.append(shape)
                if shape in parts:
                    part["preview"] = parts[shape]
                parts[shape] = dict(visited=visited, rejected=rejected, **part)
                if path:
                    break
            incomplete = any(p.get("stopped") or p["open"] for p in parts.values())
            layers[k] = V if path else U if incomplete else X
            stages.append(dict(status=layers[k].name, parts=parts, sweeps=arc.sweeps,
                               checks=arm.meter.positions, nodes=arc.nodes, queries=arc.queries,
                               unknown_arcs=arc.unknown, ms=1000*(perf_counter()-started)))
            if path:
                break
        lo, hi = bounds(layers, at_goal=False)
        return dict(lower=lo, upper=int(hi) if path else None, path=path, stages=stages)
    finally:
        arm.meter = None
