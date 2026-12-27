"""Budgeted search for lower-travel K=2 bridges at a fixed joint endpoint."""
from collections import defaultdict
from itertools import combinations, zip_longest
from math import isfinite

import numpy as np

from .allpairs188 import allocation
from .anytime189 import Anytime, Candidates, CachedArc
from .baselines import Budget, Exhausted
from .yield14 import excess, indices

VARIANTS = ("order", "diverse", "adaptive")


class SliceEnd(Exception):
    """Interrupt a heuristic probe without expiring the outer planning budget."""


class Meter(Budget):
    until = None

    def tick(self):
        super().tick()
        if self.until is not None and self.elapsed >= self.until:
            raise SliceEnd


def allowance(variant, remaining, slack, proven):
    """Milliseconds available for a pass. No inference about feasibility is made."""
    if remaining <= 2 or slack <= .5:
        return 0.
    if variant != "adaptive":
        return min(30., .45*remaining)
    share = .18+.62*slack/(slack+30.)
    if not proven:
        share *= .65
    return min(70., share*remaining)


def templates(windows, primary, diversify):
    """All placements with 2–4 intervening axes, grouped by unordered split pair."""
    groups = defaultdict(list)
    for _, size, gap, s, b in windows:
        if 2 <= size <= 4:
            for pair in combinations(indices(gap), 2):
                if pair == primary or diversify:
                    groups[pair].append((s, b))
    return sorted(groups.items(), key=lambda v: (
        v[0] != primary, -len(set(primary).intersection(v[0])),
        (v[1][0][1] ^ v[1][0][0]).bit_count(), v[0]))


def samples(p, pair, prior):
    """Offer low-excess detours on either side of each endpoint interval."""
    choices = []
    for j in pair:
        a, b = sorted((float(p.start[j]), float(p.goal[j])))
        lo, hi = p.arm.limits[j]
        options = [(a+b)*.5, a-15., b+15., a-5., b+5., a-35., b+35., a-60., b+60.]
        if j in prior:
            old = prior[j]
            near = min(b, max(a, old))
            options = [(near+old)*.5, old]+options
        choices.append(list(dict.fromkeys(x for x in options
            if lo <= x <= hi and min(abs(a-x), abs(b-x)) > 1e-8)))
    a, b = choices
    # Diagonal enumeration gives both axes early chances to leave their spans.
    for diagonal in range(len(a)+len(b)-1):
        for i in range(max(0, diagonal-len(b)+1), min(diagonal+1, len(a))):
            yield a[i], b[diagonal-i]


class ScheduledCandidates(Candidates):
    def probes(self):
        for step in super().probes():
            if self.p.best and not self.p.passes:
                self.p.polish()
            yield step


class Scheduled(Anytime):
    def __init__(self, arc, target, emit, variant):
        super().__init__(arc, target, emit)
        self.variant = variant
        self.passes = self.tested = self.improved = 0
        self.spent = 0.
        self.pairs = set()
        self.attempted = set()

    def doubles(self):
        self.double = ScheduledCandidates(self)
        return self.double.probes()

    def pair_search(self, proposals, more):
        if self.best and self.variant == "adaptive" and self.k_min == 2 and self.passes < 2:
            self.polish()
        return super().pair_search(proposals, more)

    def polish(self):
        if self.move or not self.best or len(self.best) != len(self.bits)+2:
            return
        self.passes += 1
        start = self.meter.elapsed
        # The net rotation is a lower bound even while K=1 is unresolved.
        slack = self.key[1]-max(self.base, self.bound if self.k_min == 2 else self.base)
        duration = allowance(self.variant, self.meter.ms-start, slack, self.k_min == 2)
        if not duration:
            return
        old_source = self.source
        self.meter.until = start+duration
        self.source = "polish"
        try:
            self.explore()
        except SliceEnd:
            pass
        finally:
            self.meter.until = None
            self.source = old_source
            self.spent += self.meter.elapsed-start

    def explore(self):
        primary = tuple(j-1 for j in allocation(self.best))
        prior = {}
        for j, t in self.best:
            if j-1 in primary:
                prior.setdefault(j-1, t)
        groups = templates(self.double.windows(), primary, self.variant != "order")
        for start in range(0, max((len(w) for _, w in groups), default=0), 3):
            self.batch([(p, w[start:start+3]) for p, w in groups if start < len(w)], prior)

    def batch(self, groups, prior):
        streams = [samples(self, pair, prior) for pair, _ in groups]
        for batch in zip_longest(*streams):
            for (pair, windows), point in zip(groups, batch):
                self.meter.tick()
                margin = self.key[1]-self.base
                if margin <= self.epsilon:
                    return
                if point is None or sum(excess(x, self.start[j], self.goal[j])
                                        for j, x in zip(pair, point)) >= margin-1e-8:
                    continue
                # Prefer another placement over another precision step.
                for s, b in windows:
                    for (j, k), (x, y) in ((pair, point), (pair[::-1], point[::-1])):
                        self.meter.tick()
                        args = s, b, j, k, x, y
                        if args in self.attempted:
                            continue
                        self.attempted.add(args)
                        self.pairs.add(pair)
                        self.tested += 1
                        path = self.double.try_angles(*args)
                        if path:
                            self.improved += 1
                            self.double.improve(*args, path)
                            break
                    else:
                        continue
                    break


def plan(arc, target, *, variant="adaptive", ms=200.):
    """New fixed-endpoint call. No archived paths, offline bounds or seed labels."""
    if variant not in VARIANTS or not isfinite(ms) or ms <= 0 or arc.arm.meter is not None:
        raise ValueError("Invalid method, budget or overlapping query")
    if isinstance(arc, CachedArc):
        arc.edges.clear()
    events = []
    meter = arc.arm.meter = Meter(ms=ms)
    search = None
    try:
        search = Scheduled(arc, np.asarray(target, float), events.append, variant)
        stop = search.search()
    except Exhausted as exc:
        stop = str(exc)
    finally:
        elapsed = meter.elapsed
        arc.arm.meter = None
    if search is None:
        return dict(stop=stop, ms=elapsed, checks=meter.checks, events=[], passes=0,
                    polish_ms=0., tested=0, pairs=[], improvements=0)
    return dict(stop=stop, ms=elapsed, checks=meter.checks, events=events,
                passes=search.passes, polish_ms=search.spent, tested=search.tested,
                pairs=sorted((j+1, k+1) for j, k in search.pairs), improvements=search.improved)
