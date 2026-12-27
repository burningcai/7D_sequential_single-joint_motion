"""Deadline-aware single-joint search on native geometry. No offline paths as inputs."""
from math import inf, isfinite

import numpy as np

from .allpairs188 import Family, allocations
from .boxes187 import travel
from .baselines import Budget, Exhausted
from .ik import IKSolver
from .multisplit186 import DoubleBridge
from .native_arc175 import NativeArc
from .propagate15 import Propagation


class CachedArc(NativeArc):
    """Exact sweep memoization for one immutable scene and one planning call."""

    def __init__(self, arm):
        super().__init__(arm)
        self.edges = {}

    def check(self, qpos, joint, target):
        key = np.asarray(qpos, dtype=float).tobytes(), joint, target
        if key not in self.edges:
            self.edges[key] = super().check(qpos, joint, target)
        return self.edges[key]


class Candidates(DoubleBridge):
    """Order short reachable prefix/suffix gaps before the full continuous search."""

    def proposals_in_order(self):
        batches = []
        for rank, _, gap, s, b in self.windows():
            # Short gaps near the base affect more distal links. Explore a
            # wider range there before adding new, more distal gap joints.
            for level, delay in ((3, 0), (7, 3), (13, 11)):
                batches.append((4*rank+gap.bit_length()+delay, gap, level, s, b))
        for _, gap, level, s, b in sorted(batches):
            self.p.meter.tick()
            for j, k, x, y in self.proposals(s, b, level):
                yield s, b, j, k, x, y

    def probes(self):
        refined = set()
        for args in self.proposals_in_order():
            self.p.meter.tick()
            path = self.try_angles(*args)
            if path:
                s, b, j, k, _, _ = args
                full = self.p.forward[s]+path+self.p.backward[b]
                if (j, k) not in refined or travel(self.p.start, full) < self.p.key[1]:
                    refined.add((j, k))
                    self.improve(*args, path)
            yield


def slice_work(iterator, meter, duration):
    """Run whole probes. The enclosing deadline remains active inside probes."""
    end = meter.elapsed+duration
    for _ in iterator:
        if meter.elapsed >= end:
            return True
    return False


class Anytime(Propagation):
    """Keep a lexicographic incumbent while interleaving K=1 and K=2 work."""

    def __init__(self, arc, target, emit, *, alternate=True):
        super().__init__(arc, target)
        self.emit = emit
        self.alternate = alternate
        self.k_min = 0
        self.bound = self.base
        self.source = "direct"
        self.double = None
        self.cells = 0
        self.last = None

    def publish(self):
        if self.best is None:
            return
        n, upper = self.key
        k = n-len(self.bits)
        if k < self.k_min:
            raise AssertionError("Contradictory command-count bound")
        low = min(upper, self.bound) if k == self.k_min else None
        if low is not None and self.bound > upper+1e-7:
            raise AssertionError("Contradictory angular bound")
        stamp = self.key, self.k_min, low
        if self.last == stamp:
            return
        self.last = stamp
        event = dict(commands=n, extra=k, min_extra=self.k_min, upper_deg=upper,
                     lower_deg=low, gap_deg=None if low is None else upper-low,
                     path=tuple(self.best), stage=self.source, checks=self.meter.checks,
                     cells=self.cells)
        elapsed = self.meter.elapsed
        if elapsed <= self.meter.ms:
            self.emit(dict(event, ms=elapsed))

    def accept(self, path, move=None):
        super().accept(path, move)
        self.publish()

    def wide_search(self, forward, backward):
        # The short connectors run synchronously. The wider layers are scheduled
        # alongside double-split candidates instead of blocking their first probe.
        pass

    def singles(self):
        for step in (0, 35, -35, 15, -15, 60, -60):
            for j in self.bits:
                a, z = float(self.start[j]), float(self.goal[j])
                x = a+step if step else (a+z)*.5
                lo, hi = self.arm.limits[j]
                if not lo <= x <= hi or min(abs(x-a), abs(x-z)) < 1e-8:
                    continue
                result = self.layer(self.forward, self.backward, j, x)
                if result is not None:
                    s, b, middle = result
                    self.accept_bridge(self.forward, self.backward, s, b, j, x, middle)
                    if self.move["extra_deg"] > 0:
                        self.refine(self.forward, self.backward, s, b, j, x)
                    return
                yield

    def single_proof(self):
        graphs = [self.make_layer(j) for j in self.bits]
        while graphs:
            self.meter.expand()
            graph = min(graphs, key=lambda g: (g.low, g.j))
            upper = self.move["extra_deg"] if self.move else inf
            floor = min(graph.low, self.unresolved, upper)
            if floor == inf:
                if self.k_min == 1:
                    self.k_min, self.bound = 2, self.base
                    self.publish()
                return
            self.bound = self.base+floor
            self.publish()
            if graph.low == inf or (self.move and graph.low >= upper-self.epsilon):
                return
            self.probes += 1
            graph.probe()
            yield

    def doubles(self):
        self.double = Candidates(self)
        return self.double.probes()

    def pair_search(self, proposals, more):
        # Each allocation gets a frontier even if no heuristic proposal worked.
        # A shared cutoff trims only angles that cannot beat the incumbent.
        cache, verdicts = {}, {}
        groups = []
        windows = self.double.windows()
        initial = self.key[1] if self.key else inf
        for axes in allocations(self.start, self.goal):
            self.meter.tick()
            f = Family(self.arc, self.goal, axes, None, cache, verdicts)
            f.push(f.restrict(initial), set(), set(), initial-self.epsilon)
            mask = sum(1 << (j-1) for j in set(axes))
            f.priority = min((size for _, size, gap, _, _ in windows if gap & mask == mask),
                             default=len(self.bits)+1)
            groups.append(f)
        while True:
            self.meter.tick()
            upper = self.key[1] if self.key else inf
            if self.k_min == 2:
                low = min(f.lower for f in groups)
                self.bound = min(upper, low)
                self.publish()
                if low == inf and self.best is None:
                    return "excluded"
                if self.best is not None and upper-low <= self.epsilon+1e-10:
                    return "bounded"
            live = [f for f in groups if f.queue and f.queue[0][0] < upper-self.epsilon]
            if not live:
                return "unresolved"
            if more:
                self.source = "candidates"
                more = slice_work(proposals, self.meter, 12.)
            self.source = "intervals"
            end = self.meter.elapsed+45.
            while live:
                # Double the number of probes per round. Within a tied round
                # try pairs supported by the smallest reachable gap first.
                f = min(live, key=lambda a: (a.queue[0][0], a.stats["cells"].bit_length(),
                                             a.priority, a.stats["cells"]))
                upper = self.key[1] if self.key else inf
                if f.queue[0][0] >= upper-self.epsilon:
                    break
                f.step(upper, self.epsilon, .002)
                self.cells += 1
                if f.upper < upper:
                    self.accept(f.best)
                if not f.queue:
                    live.remove(f)
                if self.meter.elapsed >= end:
                    break

    def search(self):
        unknown = self.arc.unknown
        self.forward = self.subsets()
        if self.active in self.forward:
            self.accept(self.forward[self.active])
            return "direct"
        self.k_min = int(self.arc.unknown == unknown)
        self.backward = self.subsets(reverse=True)
        if self.arc.unknown != unknown:
            self.unresolved = 0.
        self.source = "short"
        self.initial_path()
        proposals = self.doubles()
        more = True
        for stage, iterator in (("layers", self.singles()), ("propagation", self.single_proof())):
            if self.move and self.move["extra_deg"] <= self.epsilon:
                return "bounded" if self.k_min == 1 else "unresolved"
            if stage == "layers" and self.move:
                continue
            while True:
                self.source = stage
                if not slice_work(iterator, self.meter, 12.):
                    break
                if self.alternate and more and not self.best:
                    self.source = "candidates"
                    more = slice_work(proposals, self.meter, 12.)
        if self.move:
            return ("bounded" if self.k_min == 1 and self.key[1]-self.bound <= self.epsilon+1e-10
                    else "unresolved")
        if not self.best and more:
            self.source = "candidates"
            more = slice_work(proposals, self.meter, 60.)
        return self.pair_search(proposals, more)


def plan(arc, seed, *, ms=200., fixed_target=None, alternate=True, on_update=None):
    """Run a fresh query, including IK. Callers replay returned plans before use."""
    if not isfinite(ms) or ms <= 0:
        raise ValueError("Expected a positive finite deadline")
    arm = arc.arm
    if arm.meter is not None:
        raise ValueError("An active arm meter cannot be replaced")
    if isinstance(arc, CachedArc):
        arc.edges.clear()
    events = []

    def emit(event):
        events.append(event)
        if on_update:
            on_update(event.copy())

    target = search = None
    meter = arm.meter = Budget(ms=ms)
    try:
        if fixed_target is None:
            ik = IKSolver(arm, edge_check=arc.can_execute_from)
            target = next((q for _, q in ik.candidates(np.random.default_rng(seed))), None)
        else:
            target = np.asarray(fixed_target, float)
        if target is None:
            stop = "no_endpoint"
        else:
            search = Anytime(arc, target, emit, alternate=alternate)
            stop = search.search()
    except Exhausted as exc:
        stop = str(exc)
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    return dict(target=None if target is None else target.tolist(), stop=stop,
                first_ms=events[0]["ms"] if events else None, elapsed_ms=elapsed,
                checks=meter.checks, attempts=meter.attempts, events=events,
                path=events[-1]["path"] if events else None,
                cells=search.cells if search else 0)
