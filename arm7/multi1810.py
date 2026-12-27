"""Budgeted position planning across IK endpoints, with one shared clock per query."""
from math import inf, isfinite

import numpy as np

from .anytime189 import Anytime, CachedArc, plan as fixed_plan, slice_work
from .baselines import Budget, Exhausted
from .ik import IKSolver

METHODS = ("first8", "first64", "direct64", "batch64", "joint64")
FOLLOWUP = ("first8", "first64", "joint64", "guard64")
LIMIT = 64
SLICE_MS = 12.


class Endpoint(Anytime):
    """Keep prefix/suffix tables and coroutine state local to one IK solution."""

    def screen(self):
        before = self.arc.unknown
        self.forward = self.subsets()
        if self.active in self.forward:
            self.accept(self.forward[self.active])
            return True
        self.k_min = int(self.arc.unknown == before)
        self.rounds = 0
        return False

    def priority(self):
        # This frontier only emits detours. A rejected direct ordering (including
        # unknown arcs) cannot reappear, even if its infeasibility is unproved.
        return len(self.bits)+max(1, self.k_min), self.base

    def detours(self):
        before = self.arc.unknown
        self.backward = self.subsets(reverse=True)
        if not self.k_min or self.arc.unknown != before:
            self.unresolved = 0.
        self.source = "short"
        self.initial_path()
        yield
        proposals = self.doubles()
        more = True
        for stage, seq in (("layers", self.singles()), ("propagation", self.single_proof())):
            if self.move and self.move["extra_deg"] <= self.epsilon:
                return
            if stage == "layers" and self.move:
                continue
            while True:
                self.source = stage
                if not slice_work(seq, self.meter, SLICE_MS):
                    break
                yield
                if more and self.best is None:
                    self.source = "candidates"
                    more = slice_work(proposals, self.meter, SLICE_MS)
                    yield
        if self.move:
            return
        if more and self.best is None:
            self.source = "candidates"
            more = slice_work(proposals, self.meter, SLICE_MS)
            yield
        # Run the costlier full pair search only after the other endpoints
        # have had their short, single-split and double-candidate probes.
        self.pair_args = proposals, more


class Schedule:
    def __init__(self, arc, method, on_update):
        self.arc, self.method, self.on_update = arc, method, on_update
        self.meter = arc.arm.meter
        self.events = []
        self.key = (inf, inf)
        self.pending, self.pairs = [], []
        self.screened = self.blocked = self.slices = self.pruned = 0
        self.first_target = None
        self.start = arc.arm.degrees

    def publish(self, index, target, event):
        key = event["commands"], event["upper_deg"]
        if key >= self.key:
            return
        # No fixed-endpoint optimality bounds are transferred to the IK problem.
        update = dict(attempt=index, target=tuple(target.tolist()), path=event["path"],
                      commands=key[0], rotation_deg=key[1], extra=event["extra"],
                      stage=event["stage"])
        now = self.meter.elapsed
        if now <= self.meter.ms:
            self.key = key
            self.events.append(dict(update, ms=now))
            if self.on_update:
                self.on_update(self.events[-1].copy())

    def close(self):
        # Suspended generators retain MuJoCo workspaces until closed.
        for p in self.pending:
            p.work.close()
        for p in self.pairs:
            p.pair_args[0].close()

    def advance(self):
        for p in self.pending:
            if p.priority() >= self.key:
                p.work.close()
        self.pending = [p for p in self.pending if p.priority() < self.key]
        if not self.pending:
            return False
        p = min(self.pending, key=lambda x: (x.rounds, x.priority()))
        self.meter.tick()
        p.rounds += 1
        self.slices += 1
        try:
            next(p.work)
        except StopIteration:
            self.pending.remove(p)
            if hasattr(p, "pair_args"):
                self.pairs.append(p)
        return True

    def search(self, seed):
        ik = IKSolver(self.arc.arm, edge_check=self.arc.can_execute_from)
        since_slice = 0
        for i, q in ik.candidates(np.random.default_rng(seed), attempts=LIMIT):
            self.meter.tick()
            if self.first_target is None:
                self.first_target = q.tolist()
            delta = np.abs(q-self.start)
            if (int(np.count_nonzero(delta > 1e-10)), float(delta.sum())) >= self.key:
                self.pruned += 1
                continue
            # Capture by value: these searches can resume after many IK draws.
            def emit(event, index=i, target=q):
                self.publish(index, target, event)

            self.screened += 1
            if self.method == "first64":
                return Anytime(self.arc, q, emit).search()
            p = Endpoint(self.arc, q, emit)
            if p.screen():
                continue
            self.blocked += 1
            if self.method == "direct64" or p.priority() >= self.key:
                continue
            p.work = p.detours()
            self.pending.append(p)
            since_slice += 1
            if self.method in ("joint64", "guard64") and (self.blocked == 1 or since_slice >= 2):
                self.advance()
                since_slice = 0
                if self.method == "guard64":
                    # Keep the first viable frontier until a plan is available
                    # or its fast probes are exhausted. Other IK draws must wait.
                    while not self.events and self.advance():
                        pass
        if self.first_target is None:
            return "no_endpoint"
        while self.advance():
            pass
        for p in sorted(self.pairs, key=lambda x: x.priority()):
            if p.priority() < self.key:
                p.pair_search(*p.pair_args)
        return "finished"


def plan(arc: CachedArc, seed, *, method="joint64", ms=200., fixed_target=None, on_update=None):
    """Absolute angles in degrees. The first and best event each own their target."""
    if method not in METHODS + FOLLOWUP or not isfinite(ms) or ms <= 0:
        raise ValueError("Expected a known method and a finite positive budget")
    arm = arc.arm
    if arm.meter is not None:
        raise ValueError("An active arm meter cannot be replaced")
    if fixed_target is not None or method == "first8":
        updates = []

        def forward(e):
            if updates and (e["commands"], e["upper_deg"]) >= (
                    updates[-1]["commands"], updates[-1]["rotation_deg"]):
                return
            goal = arm.degrees.copy()
            for j, angle in e["path"]:
                goal[j-1] = angle
            if fixed_target is not None:
                goal[:] = fixed_target
            updates.append(dict(attempt=arm.meter.attempts, target=tuple(goal.tolist()),
                                path=e["path"], commands=e["commands"], extra=e["extra"],
                                rotation_deg=e["upper_deg"], stage=e["stage"], ms=e["ms"]))
            if on_update:
                on_update(updates[-1].copy())

        raw = fixed_plan(arc, seed, fixed_target=fixed_target, ms=ms, on_update=forward)
        target = raw["target"]
        stats = dict(ms=raw["elapsed_ms"], checks=raw["checks"], stop=raw["stop"],
                     attempts=raw["attempts"], endpoints=int(target is not None and fixed_target is None),
                     first_target=target, screened=int(target is not None), pruned=0,
                     blocked=None, slices=0)
    else:
        arc.edges.clear()
        meter = arm.meter = Budget(ms=ms)
        try:
            scheduler = Schedule(arc, method, on_update)
            try:
                stop = scheduler.search(seed)
            finally:
                scheduler.close()
        except Exhausted as exc:
            stop = str(exc)
        finally:
            elapsed = meter.elapsed
            arm.meter = None
        updates = scheduler.events
        stats = dict(ms=elapsed, checks=meter.checks, stop=stop, attempts=meter.attempts,
                     endpoints=meter.endpoints, first_target=scheduler.first_target,
                     screened=scheduler.screened, pruned=scheduler.pruned,
                     blocked=scheduler.blocked, slices=scheduler.slices)
    best = updates[-1] if updates else None
    return dict(method=method, **stats, events=updates,
                first_ms=updates[0]["ms"] if updates else None,
                path=best["path"] if best else None, target=best["target"] if best else None)
