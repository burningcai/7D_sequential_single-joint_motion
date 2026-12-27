"""Joint allocation and interval search for exactly two extra commands."""
from collections import Counter
import heapq
from itertools import combinations_with_replacement, count
from math import inf, isfinite

from .baselines import Exhausted
from .boxes187 import BoxSearch, at, crossing, minimum, obstructed, travel


def allocations(start, goal):
    """Public one-based joint indices. A singleton moves a stationary axis twice."""
    active, still = [], []
    for j, (a, b) in enumerate(zip(start, goal, strict=True), 1):
        (active if abs(a-b) > 1e-10 else still).append(j)
    return [*combinations_with_replacement(active, 2), *((j,) for j in still)]


def allocation(path):
    counts = Counter(j for j, _ in path)
    return tuple(sorted(j for j, n in counts.items() for _ in range(n-1)))


class Family(BoxSearch):
    """Keep a local frontier. Only a valid solution may set a local upper bound."""
    def __init__(self, arc, goal, axes, initial, cache, verdicts, *, deep=True):
        super().__init__(arc, goal, axes, incumbent=initial)
        self.cache, self.verdicts = cache, verdicts
        self.deep = deep
        self.queue = []
        self.serial = count()
        self.closed = inf
        self.cutoff = inf
        self.checks = 0
        self.stats["deep_rejections"] = 0

    def restrict(self, upper):
        # The discarded complement costs at least upper, but may be feasible.
        self.cutoff = upper
        base = sum(abs(x-y) for x, y in zip(self.start, self.goal))
        pad = max(0., (upper-base)/2)+1e-9
        bounds = []
        for joint in self.axes:
            j = joint-1
            a, b = sorted((self.start[j], self.goal[j]))
            lo, hi = map(float, self.arm.limits[j])
            bounds.append((max(a-pad, lo), min(b+pad, hi)))
        return tuple(bounds)

    @property
    def lower(self):
        return min(self.closed, self.cutoff, self.upper, self.queue[0][0] if self.queue else inf)

    def push(self, box, dead, banned, threshold):
        low = minimum(self.seq, box)
        if low >= threshold:
            self.stats["pruned"] += 1
            self.closed = min(self.closed, low)
        else:
            heapq.heappush(self.queue, (low, next(self.serial), box, dead, banned))

    def edge(self, pose, j, dest, point, box):
        uncertain = super().edge(pose, j, dest, point, box)
        if not self.deep or not uncertain or max(box[i][1]-box[i][0] for i in uncertain) > .5:
            return uncertain
        q = tuple(at(s, point) for s in pose)
        t = at(dest, point)
        if self.cache[q, j, t].status not in ("contact", "blocked"):
            return uncertain
        # A shallow first hit may hide deeper contacts on the same sweep.
        # Sample witnesses only, never accept an edge from these probes.
        for divisions in (16, 32):
            for k in range(1, divisions, 2):
                witness = list(q)
                angle = q[j]+(t-q[j])*k/divisions
                witness[j], sweep = crossing(pose[j], dest, angle, point, box)
                ranges = [(h, box[s]) for h, s in enumerate(pose) if h != j and isinstance(s, int)]
                if sweep[0] < sweep[1]:
                    ranges.append((j, sweep))
                if obstructed(self.arc, witness, ranges):
                    self.stats["blocked"] += 1
                    self.stats["deep_rejections"] += 1
                    self.stats["two_dimensional"] += int(len(ranges) == 2)
                    return None
        return uncertain

    def split_candidates(self, route, point):
        # A path may have several doubtful edges. Splitting only the first
        # can over-refine x while a broad y still hides a later obstruction.
        if not route.uncertain:
            return set()
        pose = [s[0] for s in self.seq]
        progress = list(self.root)
        varying = set()
        for joint, t in route.path:
            j = joint-1
            progress[j] += 1
            dest = self.seq[j][progress[j]]
            hit = self.cache[tuple(at(s, point) for s in pose), j, t]
            if not hit.free:
                varying.update(s for s in (*pose, dest) if isinstance(s, int))
            pose[j] = dest
        return varying

    def step(self, upper, epsilon, width):
        # Do not remove a cell until its probe and all optional refinement have
        # finished. Interruption cannot invalidate the lower bound.
        low, _, box, dead, banned = self.queue[0]
        point = tuple(.5*(a+b) for a, b in box)
        self.arm.meter.expand()
        route = self.route(point, box, dead, banned)
        self.arm.meter.tick()
        if route is not None and not route.uncertain:
            value = travel(self.start, route.path)
            if value < self.upper:
                self.best, self.upper = route.path, value
                self.stats["updates"] += 1
                self.refine(route.path, epsilon)
        heapq.heappop(self.queue)
        self.stats["cells"] += 1
        if route is None:
            self.stats["rejected"] += 1
            return
        threshold = min(upper, self.upper)-epsilon
        if low >= threshold:
            self.stats["pruned"] += 1
            self.closed = min(self.closed, low)
            return
        available = [i for i, (a, b) in enumerate(box) if b-a > width and a < point[i] < b]
        if not available:
            self.stats["unresolved"] += 1
            self.closed = min(self.closed, low)
            return
        varying = self.split_candidates(route, point)
        k = max(available, key=lambda i: (i in varying, box[i][1]-box[i][0]))
        a, b = box[k]
        self.push(box[:k]+((a, point[k]),)+box[k+1:], dead.copy(), banned.copy(), threshold)
        self.push(box[:k]+((point[k], b),)+box[k+1:], dead, banned, threshold)


class AllPairs:
    """Search all K=2 multiplicities at a single fixed endpoint, from one known path."""

    def __init__(self, arc, goal, path, *, deep=True):
        self.arm = arc.arm
        self.arc = arc
        self.initial = allocation(path)
        pairs = allocations(self.arm.degrees, goal)
        if self.initial not in pairs:
            raise ValueError("Expected a feasible K=2 allocation")
        cache, verdicts = {}, {}
        self.families = [Family(arc, goal, axes, path if axes == self.initial else None,
                                cache, verdicts, deep=deep) for axes in pairs]
        self.winner = self.families[pairs.index(self.initial)]

    def run(self, *, epsilon=.5, width=.002, max_cells=50000):
        if (not isfinite(epsilon) or epsilon <= 0 or not isfinite(width) or width <= 0
                or max_cells <= 0 or self.arm.meter is None):
            raise ValueError("Expected positive limits and a search meter")
        if self.families[0].cutoff != inf:
            raise RuntimeError("Create a fresh search for a new run")
        meter = self.arm.meter
        start_upper = self.winner.upper
        for f in self.families:
            f.push(f.restrict(start_upper), set(), set(), start_upper-epsilon)
        limit = "unresolved"
        for _ in range(max_cells):
            live = [f for f in self.families if f.queue]
            if not live:
                break
            # Tie-break by work done so that all allocations receive a probe.
            f = min(live, key=lambda p: (p.queue[0][0], p.stats["cells"]))
            if f.queue[0][0] >= self.winner.upper-epsilon:
                break
            before = meter.checks
            try:
                f.step(self.winner.upper, epsilon, width)
            except Exhausted as exc:
                limit = str(exc)
                break
            finally:
                f.checks += meter.checks-before
                if f.upper < self.winner.upper:
                    self.winner = f
        else:
            limit = "cells"
        upper = self.winner.upper
        lower = min(f.lower for f in self.families)
        details = []
        for f in self.families:
            details.append(dict(axes=f.axes, lower_deg=f.lower, checks=f.checks,
                                frontier=len(f.queue), upper_deg=f.upper if f.best else None,
                                **f.stats))
        return dict(stop="bounded" if upper-lower <= epsilon+1e-10 else limit,
                    initial_axes=self.initial, axes=self.winner.axes,
                    lower_deg=lower, upper_deg=upper, gap_deg=upper-lower,
                    path=self.winner.best, families=details,
                    cells=sum(f.stats["cells"] for f in self.families))
