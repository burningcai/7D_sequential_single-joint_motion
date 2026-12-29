"""Time-limited, four-layer paired search. No global queue or visit-count cap."""
from collections import deque
from itertools import combinations
from time import perf_counter

import numpy as np

from .ablate1825 import AblatedGeometry, witness_only
from .cover1825 import Counter, Meter, RADII, TYPES, WIDTH, probes_in, roots
from .orders1825 import U, V, X, inspect
from .triples1812 import PAD, TOLERANCE, norm
from .wordbb1825 import strings, test_word

METHODS = ("full", "generic_bb", "no_box_collision", "no_projection")
CUTS = (200, 1000, 5000)
BATCH = 4096
PROBES = 128
SLICE = .012


class Budget(Counter):
    def __init__(self, start, limit):
        super().__init__()
        self.start, self.limit = start, limit
        self.boxes = self.local = self.collisions = self.position = 0

    def check(self):
        super().check()
        if self.positions % 32 == 0:
            self.guard()

    def elapsed(self):
        return 1000*(perf_counter()-self.start)

    def guard(self):
        if self.elapsed() > self.limit:
            raise TimeoutError


def initial(geo, shape, covers, entries):
    """Each descriptor maps a row of command variables to sorted terminal axes."""
    d = len(shape.split("+"))
    if entries is not None:
        return entries, geo.limits[np.array([e[0] for e in entries])]
    if "2" in shape:
        rows = list(roots(geo, covers[d], shape))
        return [(counts, ids, list(range(d))) for counts, ids, _ in rows], np.array(
            [box for _, _, box in rows])
    groups = []
    for ids in combinations(range(len(geo.start)), d):
        counts = tuple(int(j in ids) for j in range(len(geo.start)))
        groups.append((counts, ids, list(range(d))))
    covers[d] = []
    return groups, geo.limits[np.array([g[1] for g in groups])]


def solve_cell(arc, geo, descriptor, box, point):
    if geo.variant == "generic_bb":
        return test_word(arc, *descriptor, box, point)
    counts = descriptor[0]
    if geo.variant == "no_box_collision":
        path = witness_only(arc, counts, box, point)
        return path or 0
    status, path = inspect(arc, "memo", counts, box, point)
    return path if status == V else -1 if status == X else 0


def stream(arc, geo, shape, covers, entries, budget, stats):
    """Breadth-first batches. Yield between batches and small sets of local probes."""
    groups, domains = initial(geo, shape, covers, entries)
    stats["roots"] = len(groups)
    if not groups:
        return ()
    axes = np.array([e[1] for e in groups])
    final = np.array([e[2] for e in groups])
    d = axes.shape[1]
    save = entries is None and "2" not in shape and d in (2, 3)
    queue = deque([(np.arange(len(groups)), domains, np.zeros(len(groups), bool))])
    while queue:
        pool, box_pool, local_pool = queue.popleft()
        for offset in range(0, len(pool), BATCH):
            budget.guard()
            idx = pool[offset:offset+BATCH]
            boxes = box_pool[offset:offset+BATCH]
            local = local_pool[offset:offset+BATCH]
            row = np.arange(len(idx))
            terminal = boxes[row[:, None], final[idx]]
            lower, span = geo.bounds(axes[idx], terminal)
            if not np.isfinite(lower).all() or not np.isfinite(span).all():
                raise ValueError("Invalid geometry")
            budget.boxes += len(idx)
            keep = lower <= TOLERANCE+PAD
            stats["position"] += int((~keep).sum())
            budget.position += int((~keep).sum())
            ready = keep & (local | (span.sum(axis=1) <= RADII[d-1]))
            split = np.full(len(idx), -1, int)
            wide = np.flatnonzero(keep & ~ready)
            split[wide] = final[idx[wide], span[wide].argmax(axis=1)]
            todo = np.flatnonzero(ready)
            for first in range(0, len(todo), PROBES):
                budget.guard()
                subset = todo[first:first+PROBES]
                probes = probes_in(geo, axes[idx[subset]], terminal[subset])
                for i, probe in zip(subset, probes, strict=True):
                    budget.guard()
                    descriptor = groups[idx[i]]
                    box = tuple(map(tuple, boxes[i].tolist()))
                    if save and not local[i]:
                        covers[d].append((descriptor[1], box))
                    mid = boxes[i].mean(axis=1)
                    x = mid.copy()
                    x[final[idx[i]]] = probe
                    point = tuple(x.tolist())
                    budget.local += 1
                    result = solve_cell(arc, geo, descriptor, box, point)
                    if result == -1:
                        budget.collisions += 1
                        stats["collision"] += 1
                    elif result:
                        if entries is not None:
                            return tuple((j+1, x) for j, x in zip(descriptor[0], point, strict=True))
                        return result
                    else:
                        allowed = [j for j, (a, b) in enumerate(box)
                                   if b-a > WIDTH and a < mid[j] < b]
                        if allowed:
                            last = descriptor[2]
                            split[i] = max(allowed, key=lambda j: span[i, last.index(j)] if j in last
                                           else .001*(box[j][1]-box[j][0]))
                        else:
                            stats["unknown"] += 1
                    if budget.local % 8 == 0:
                        yield
            use = np.flatnonzero(split >= 0)
            if len(use):
                cut = split[use]
                rows = np.arange(len(use))
                left = boxes[use]
                right = left.copy()
                center = left[rows, cut].mean(axis=1)
                left[rows, cut, 1] = right[rows, cut, 0] = center
                queue.append((np.tile(idx[use], 2), np.concatenate((left, right)),
                              np.tile(ready[use], 2)))
                stats["split"] += len(use)
            yield
    if stats["roots"]+stats["split"] != stats["position"]+stats["collision"]+stats["unknown"]:
        raise ValueError("Incomplete branch accounting")
    return ()


def layer(arc, geo, depth, covers, budget, parts):
    pools = strings(len(geo.start), depth) if geo.variant == "generic_bb" else {}
    active = deque()
    for shape in TYPES[depth-1]:
        part = parts[shape] = dict(roots=0, split=0, position=0, collision=0, unknown=0)
        active.append(stream(arc, geo, shape, covers, pools.get(shape), budget, part))
    while active:
        job = active.popleft()
        end = perf_counter()+SLICE
        while True:
            budget.guard()
            try:
                next(job)
            except StopIteration as stop:
                if stop.value:
                    return V, stop.value
                break
            if perf_counter() >= end:
                active.append(job)
                break
    return (U if any(s["unknown"] for s in parts.values()) else X), ()


def search(arm, name, limit=CUTS[-1]):
    if name not in METHODS or arm.meter is not None or limit <= 0:
        raise ValueError("Invalid run")
    arc = Meter(arm)
    covers, stages = {}, []
    path = ()
    reason = "depth"
    budget = Budget(perf_counter(), limit)
    arm.meter = budget
    try:
        geo = AblatedGeometry(arm, name)
        if norm(geo.goal-geo.tcp) <= TOLERANCE+PAD:
            raise ValueError("Trivial source")
        for depth in range(1, 5):
            parts = {}
            verdict, proposed = layer(arc, geo, depth, covers, budget, parts)
            ms = budget.elapsed()
            if ms > limit:
                raise TimeoutError
            stages.append(dict(ms=ms, status=verdict.name, parts=parts))
            if verdict == V:
                path = proposed
                reason = "witness"
                break
    except TimeoutError:
        reason = "timeout"
    finally:
        arm.meter = None
    return dict(stages=stages, path=path, stop=reason, ms=budget.elapsed(), boxes=budget.boxes,
                local=budget.local, position=budget.position, collision=budget.collisions,
                sweeps=arc.sweeps, checks=budget.positions, queries=arc.queries,
                unknown_arcs=arc.unknown)
