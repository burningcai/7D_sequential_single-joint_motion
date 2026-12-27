"""Optimistic interval propagation for a single split joint at a fixed IK endpoint.

Intervals are closed outer approximations. Search may skip an unresolved
neighbourhood only if its lower bound is retained in the certificate.
"""
from math import inf, radians

import numpy as np

from .baselines import Exhausted
from .witness15 import exclusion
from .yield14 import YieldSearch, indices


def union(parts):
    result = []
    for lo, hi in sorted(parts):
        if result and lo <= result[-1][1]:
            if hi > result[-1][1]:
                result[-1] = (result[-1][0], hi)
        else:
            result.append((lo, hi))
    return result


def intersect(left, right):
    result = []
    i = j = 0
    while i < len(left) and j < len(right):
        a, b = left[i]
        c, d = right[j]
        if max(a, c) <= min(b, d):
            result.append((max(a, c), min(b, d)))
        if b < d:
            i += 1
        else:
            j += 1
    return result


def contains(parts, x):
    return any(lo <= x <= hi for lo, hi in parts)


def remove(parts, lo, hi):
    # The excluded band itself must be known blocked, including its ends.
    result = []
    for a, b in parts:
        if b < lo or hi < a:
            result.append((a, b))
            continue
        if a < lo:
            result.append((a, lo))
        if hi < b:
            result.append((hi, b))
    return result


def choice(parts, a, b, epsilon):
    """A point within epsilon of the best possible excess in the outer set."""
    start, end = sorted((a, b))
    best = (inf, 0., 0.)
    for lo, hi in parts:
        gap = 2*max(0., lo-end, start-hi)
        if gap == 0.:
            l, r = max(lo, start), min(hi, end)
            point = (l+r)*.5
        elif hi < start:
            point = max(hi-epsilon*.4, (lo+hi)*.5)
        else:
            point = min(lo+epsilon*.4, (lo+hi)*.5)
        best = min(best, (gap, lo-hi, point))
    return best[0], best[2]


class Layer:
    """DAG indexed by completed joints other than the temporary joint."""
    def __init__(self, search, j, *, first_only=False, entry_domain=None):
        self.search = search
        self.j = j
        self.a, self.b = float(search.start[j]), float(search.goal[j])
        self.domain = [tuple(map(float, search.arm.limits[j]))]
        self.entry, self.exit, self.steps = {}, {}, {}
        self.tail = {}
        self.low = self.x = 0.
        bit = 1 << j
        others = search.active ^ bit
        for s in range(others, -1, -1):
            if s & ~others:
                continue
            if (s | bit) in search.backward:
                self.exit[s] = self.domain
            edges = {k: self.domain for k in indices(others ^ s)
                     if (s | (1 << k)) in self.steps}
            if edges or s in self.exit:
                self.steps[s] = edges
            if edges and s in search.forward and (not first_only or s == 0):
                # Only restrict insertion. Collision witnesses use the full
                # continuous travel range even for discrete candidate sets.
                self.entry[s] = self.domain if entry_domain is None else entry_domain
        self.refresh()

    def refresh(self):
        # tail[s] = feasible exit here OR a step with a feasible suffix.
        # Insertion must be followed by at least one different joint.
        starts = []
        for s, edges in self.steps.items():
            via = []
            for k, allowed in edges.items():
                tail = self.tail[s | (1 << k)]
                if allowed and tail:
                    via.extend(tail if allowed is self.domain else intersect(allowed, tail))
            if s in self.entry and via:
                starts.extend(intersect(self.entry[s], union(via)))
            self.tail[s] = union(via+self.exit.get(s, []))
        self.outer = union(starts)
        self.low, self.x = choice(self.outer, self.a, self.b, self.search.epsilon)

    def route(self):
        x = self.x
        # Use a short route through the DAG when several support x.
        for s in self.entry:
            if not contains(self.entry[s], x):
                continue
            path = []
            mask = s
            while True:
                if path and contains(self.exit.get(mask, []), x):
                    return s, path, mask
                for k, allowed in self.steps[mask].items():
                    child = mask | (1 << k)
                    if contains(allowed, x) and contains(self.tail[child], x):
                        path.append((mask, k))
                        mask = child
                        break
                else:
                    break
        raise RuntimeError("Optimistic angle has no supporting path")

    def ban(self, mask, joint, cuts, last, vertex=False):
        """Share one witness across masks differing only downstream of the pair."""
        relevant = (1 << (last+1))-1
        for s, edges in self.steps.items():
            if (s ^ mask) & relevant:
                continue
            if vertex:
                # No path can visit this vertex. Deleting outgoing arcs and
                # the return is enough to remove it from the suffix recurrence.
                for lo, hi in cuts:
                    # An insertion / return also crosses every angle between
                    # its fixed anchor and x. A blocked band is a barrier.
                    for table, anchor in ((self.entry, self.a), (self.exit, self.b)):
                        if s in table:
                            if lo <= anchor <= hi:
                                table[s] = []
                            elif anchor < lo:
                                table[s] = remove(table[s], lo, inf)
                            else:
                                table[s] = remove(table[s], -inf, hi)
                    for k in edges:
                        edges[k] = remove(edges[k], lo, hi)
            elif joint in edges:
                for lo, hi in cuts:
                    edges[joint] = remove(edges[joint], lo, hi)

    def cut(self, table, key, q, result, anchor=None, mask=None):
        """Learn an exclusion from one fixed collision witness on the swept arc."""
        x, j = self.x, self.j
        old = new = table[key]
        if result.status in ("blocked", "contact"):
            if anchor is not None:
                witness = result.angle
                q[j] = radians(witness)
                cuts, last = exclusion(self.search.arc, q, j, witness, self.domain[0])
                if cuts:
                    self.ban(key, j, cuts, last, True)
                    self.refresh()
                    return
                # Any insertion/return arc crossing this particular contact fails.
                if result.angle == anchor:
                    new = []
                elif result.angle > anchor:
                    new = remove(old, result.angle, inf)
                else:
                    new = remove(old, -inf, result.angle)
            else:
                # Keep the moving coordinate at the contact angle. The split
                # coordinate can vary. Every blocked band invalidates this edge.
                for angle, vertex in ((self.search.goal[key], True), (result.angle, False)):
                    q[key] = radians(angle)
                    cuts, last = exclusion(self.search.arc, q, j, x, self.domain[0])
                    if cuts:
                        self.ban(mask | (1 << key) if vertex else mask, key, cuts, last, vertex)
                        self.refresh()
                        return
                for cell in self.search.arc.intervals(q, j+1):
                    if cell.status == "blocked":
                        new = remove(new, cell.lo, cell.hi)
        if contains(new, x):
            # Neither a resolution limit nor an ambiguous edge proves collision.
            # Keep the entire cell's cost floor, including on interrupted runs.
            w = self.search.epsilon*.1
            gap, _ = choice(intersect(new, [(x-w, x+w)]), self.a, self.b, self.search.epsilon)
            self.search.unresolved = min(self.search.unresolved, gap)
            self.search.skips += 1
            new = remove(new, x-w, x+w)
        table[key] = new
        self.refresh()

    def probe(self):
        p, x, j = self.search, self.x, self.j
        s, moves, end = self.route()
        q = p.pose(s).copy()
        out = p.arc.check(q, j+1, x)
        if not out.free:
            self.cut(self.entry, s, q, out, self.a)
            return
        q[j] = radians(x)
        middle = []
        for mask, k in moves:
            cmd = k+1, float(p.goal[k])
            result = p.arc.check(q, *cmd)
            if not result.free:
                self.cut(self.steps[mask], k, q, result, mask=mask)
                return
            middle.append(cmd)
            q[k] = radians(cmd[1])
        result = p.arc.check(q, j+1, self.b)
        if not result.free:
            self.cut(self.exit, end, q, result, self.b)
            return
        middle.append((j+1, self.b))
        p.accept_bridge(p.forward, p.backward, s, end | (1 << j), j, x, middle)


class Propagation(YieldSearch):
    def __init__(self, checker, target, *, epsilon=.5, warm=True, trace=None):
        super().__init__(checker, target)
        if not np.isfinite(epsilon) or epsilon < 1e-6:
            raise ValueError("Expected a positive angular optimality tolerance")
        self.epsilon = epsilon
        self.warm = warm
        self.base = float(np.abs(self.start-self.goal).sum())
        self.lower = 0.
        self.unresolved = inf
        self.count_min = False
        self.skips = self.probes = 0
        self.graphs = []
        self.trace = trace

    def make_layer(self, j):
        return Layer(self, j)

    def initial_path(self):
        # Give short bridges a bounded head start before improving the bound.
        for s, b, j in self.connectors(self.forward, self.backward):
            if self.bridges == 8:
                break
            self.bridges += 1
            a, z = float(self.start[j]), float(self.goal[j])
            lo, hi = self.arm.limits[j]
            for x in ((a+z)*.5, a+15, a-15, a+35, a-35, a+60, a-60):
                if lo <= x <= hi and min(abs(x-a), abs(x-z)) > 1e-8:
                    mid = self.crossing(s, b, j, x)
                    if mid is not None:
                        self.accept_bridge(self.forward, self.backward, s, b, j, x, mid)
                        self.refine(self.forward, self.backward, s, b, j, x)
                        return
        self.wide_search(self.forward, self.backward)

    def search(self):
        unknown = self.arc.unknown
        self.forward = self.subsets()
        if self.active in self.forward:
            self.accept(self.forward[self.active])
            self.count_min = True
            return "direct"
        # No exclusion is inferred from a failure caused by subdivision limits.
        self.count_min = self.arc.unknown == unknown
        self.backward = self.subsets(reverse=True)
        if self.arc.unknown != unknown:
            self.unresolved = 0.
        if self.warm:
            self.initial_path()
            if self.move and self.move["extra_deg"] <= self.epsilon:
                return "bounded" if self.count_min else "unresolved"
        self.graphs = [self.make_layer(j) for j in self.bits]
        while self.graphs:
            if self.meter:
                self.meter.expand()
            layer = min(self.graphs, key=lambda g: (g.low, g.j))
            upper = self.move["extra_deg"] if self.move else inf
            self.lower = min(layer.low, self.unresolved, upper)
            if self.trace is not None:
                self.trace.append((self.probes, self.lower, upper))
            if self.best and upper-self.lower <= self.epsilon:
                return "bounded" if self.count_min else "unresolved"
            if layer.low == inf:
                return "excluded" if self.lower == inf else "unresolved"
            if upper < inf and layer.low >= upper-self.epsilon:
                return "unresolved"
            self.probes += 1
            layer.probe()
        return "unresolved"

    def run(self):
        try:
            self.stop = self.search()
        except Exhausted as exc:
            self.stop = str(exc)
        return self.best
