"""Online position planner. One wall clock for IK, swept edges and stopping decisions."""
from itertools import combinations
from math import degrees, inf, isfinite

import numpy as np

from .baselines import Budget, Exhausted
from .compare13 import coalesce
from .multi1810 import CachedArc, Endpoint, LIMIT, Schedule
from .sparse1811 import SubsetIK, TOLERANCE, small_supports
from .timing1813 import Profile, motion

POLICIES = ("first", "fixed", "adaptive", "full", "unranked")
FIXED_MS = 20.
FRACTION = .015
MIN_MS, MAX_MS = 8., 45.


def motion_floor(arm, profile):
    """Relax all axes to the highest speed, acceleration and initial TCP radius."""
    dist = max(0., float(np.linalg.norm(arm.goal-arm.tcp))-TOLERANCE-1e-8)
    radii = np.linalg.norm(np.cross(arm.data.xaxis, arm.tcp-arm.data.xanchor), axis=1)
    speed, accel = map(max, zip(*profile.limits(len(radii))))
    if not dist or not max(radii):
        return 0.
    return motion(0., degrees(dist/float(max(radii))), speed, accel).duration


def patience(gap_s):
    return min(MAX_MS, max(MIN_MS, FRACTION*1000*gap_s))


def ranked_masks(arm, small, profile):
    """Vectorized one-step Jacobian estimates for ordering only, never exclusion."""
    n = arm.model.nq
    jac = np.cross(arm.data.xaxis, arm.tcp-arm.data.xanchor)
    terminal = np.linalg.norm(jac[-1]) < 1e-12
    masks = small + [m for k in range(3, n+1) for m in combinations(range(n), k)]
    if terminal:
        # Still try projected anchor guesses on masks containing the last axis.
        masks = [m for m in masks if m != (n-1,)]
    if not masks:
        return [], terminal
    active = np.array([[j in mask for j in range(n)] for mask in masks])
    A = jac[None, :, :]*active[:, :, None]
    target = arm.goal-arm.tcp
    normal = A.swapaxes(1, 2) @ A + .03**2*np.eye(3)
    delta = (A @ np.linalg.solve(normal, target[:, None]))[:, :, 0]
    residual = np.linalg.norm(target-delta @ jac, axis=1)
    v, a = np.array(profile.limits(n)).T
    d = np.abs(np.rad2deg(delta))
    duration = 2*np.minimum(np.sqrt(d/a), v/a)+np.maximum(0., d/v-v/a)
    score = duration.sum(axis=1)+profile.delay*active.sum(axis=1)+10*residual
    return [masks[i] for i in np.argsort(score, kind="stable")], terminal


class TimedEndpoint(Endpoint):
    """Local detour generation keeps its own lexicographic bounds."""
    def priority(self):
        return self.time_floor

    def publish(self):
        # Do not expose fixed-endpoint angular certificates as time certificates.
        pass

    def accept(self, path, move=None):
        super().accept(path, move)
        # Even a local non-improvement in (N,L) can give a better execution time.
        self.emit(path, self.source)


class Online(Schedule):
    def __init__(self, arc, policy, profile):
        super().__init__(arc, policy, None)
        self.profile = profile
        self.key = inf
        self.cap = self.meter.ms
        self.lower = 0 if np.linalg.norm(arc.arm.tcp-arc.arm.goal) <= TOLERANCE else 1
        self.floor = motion_floor(arc.arm, profile)
        self.reference = None
        self.renewals = 0

    def deadline(self, now):
        if self.method == "first":
            raise Exhausted("first")
        if self.method == "fixed":
            self.meter.ms = min(self.cap, self.events[0]["ms"]+FIXED_MS)
        if self.method not in ("adaptive", "unranked"):
            return
        # Refresh only when execution savings since the previous refresh
        # cover all planning time spent since then.
        if self.reference is None or (self.reference[1]-self.key)*1000 > now-self.reference[0]:
            self.reference = (now, self.key)
            self.renewals += 1
        stamp, cost = self.reference
        gap = cost-self.floor-self.lower*self.profile.delay
        self.meter.ms = min(self.cap, stamp+patience(gap))

    def record(self, path, stage):
        path = tuple(coalesce(self.start, path))
        cost = self.profile.cost(self.start, path)
        if cost["total_s"] >= self.key or len(path) > 32:
            return
        now = self.meter.elapsed
        if now > self.meter.ms:
            raise Exhausted("time")
        self.key = cost["total_s"]
        self.events.append(dict(path=path, stage=stage, ms=now, **cost))
        self.deadline(now)

    def offer(self, q):
        direct = [(j+1, float(t)) for j, t in enumerate(q) if abs(t-self.start[j]) > 1e-10]
        lower = self.profile.cost(self.start, direct)["total_s"]
        if lower >= self.key:
            self.pruned += 1
            return
        self.screened += 1
        endpoint = TimedEndpoint(self.arc, q, self.record)
        endpoint.time_floor = lower
        if endpoint.screen():
            return
        self.blocked += 1
        if lower < self.key:
            endpoint.work = endpoint.detours()
            self.pending.append(endpoint)

    def search(self, seed):
        if self.lower == 0:
            self.record([], "start")
            return "at_goal"
        arm = self.arc.arm
        ik = SubsetIK(arm)
        rng = np.random.default_rng(seed)
        anchors = ik.candidates(rng, attempts=LIMIT)
        anchor = next(anchors, None)
        if anchor is not None:
            self.offer(anchor[1])
            while not self.events and self.meter.elapsed < .65*self.cap and self.advance():
                pass
        lower, small = small_supports(arm)
        self.lower = max(1, lower)
        if self.reference:
            stamp, cost = self.reference
            self.meter.ms = min(self.cap, stamp+patience(cost-self.floor-self.lower*self.profile.delay))
        if self.method == "unranked":
            n = len(self.start)
            masks = small+[m for k in range(3, n+1) for m in combinations(range(n), k)]
            terminal = np.linalg.norm(np.cross(arm.data.xaxis[-1], arm.tcp-arm.data.xanchor[-1])) < 1e-12
            if terminal:
                masks = [m for m in masks if m != (n-1,)]
        else:
            masks, terminal = ranked_masks(arm, small, self.profile)
        guess = anchor[1] if anchor else self.start+rng.normal(0., 45., len(self.start))
        for initial in (self.start, guess):
            for index, mask in enumerate(masks):
                # Promote one lower-cost blocked endpoint after a batch of direct probes.
                if index and index % 16 == 0 and self.events and any(
                        p.rounds == 0 and p.priority()+.1 < self.key for p in self.pending):
                    self.advance()
                if initial is self.start and terminal and mask[-1] == len(self.start)-1:
                    continue
                self.meter.tick()
                self.meter.attempts += 1
                q = ik.solve_mask(mask, initial)
                if q is not None:
                    self.meter.endpoints += 1
                    self.offer(q)
        # If the first endpoint and sparse probes failed, try other IK branches
        # before spending the rest of the budget on expensive continuous searches.
        if not self.events:
            for _, q in anchors:
                self.meter.tick()
                self.offer(q)
                if self.events:
                    break
        while self.advance():
            pass
        for p in sorted(self.pairs, key=lambda p: p.priority()):
            if p.priority() < self.key:
                p.pair_search(*p.pair_args)
        return "finished"


def plan(arc: CachedArc, seed, *, policy="adaptive", profile=Profile(), ms=200.):
    """Position goals only. Treat ms as a soft ceiling, reject late solutions."""
    if policy not in POLICIES or not isfinite(ms) or ms <= 0:
        raise ValueError("Expected known policy and positive finite budget")
    arm = arc.arm
    if arm.meter is not None:
        raise ValueError("An active arm meter cannot be replaced")
    arc.edges.clear()
    meter = arm.meter = Budget(ms=ms)
    try:
        search = Online(arc, policy, profile)
        try:
            stop = search.search(seed)
        except Exhausted as exc:
            stop = str(exc)
            if stop == "time" and meter.ms < ms:
                stop = "window"
        finally:
            search.close()
    finally:
        arm.meter = None
    return dict(method=policy, stop=stop, ms=meter.elapsed, deadline_ms=meter.ms,
                attempts=meter.attempts, endpoints=meter.endpoints, checks=meter.checks,
                screened=search.screened, blocked=search.blocked, pruned=search.pruned,
                renewals=search.renewals, lower_s=search.floor+search.lower*profile.delay,
                events=search.events)
