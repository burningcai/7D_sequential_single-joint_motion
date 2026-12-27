"""Continuous temporary angles for a prescribed set of joint multiplicities.

Angles are absolute degrees except for MuJoCo qpos. A cell is discarded for
collision only if every compatible route has a uniformly obstructed transition.
"""
from dataclasses import dataclass
from functools import lru_cache
import heapq
from itertools import count
from math import dist, hypot, inf, isfinite, radians, sin

import numpy as np

from .baselines import Exhausted
from .intervals import EPS, cross, sub


def project(value, interval):
    return min(max(value, interval[0]), interval[1])


def travel(start, path):
    current = list(start)
    length = 0.
    for joint, angle in path:
        length += abs(angle-current[joint-1])
        current[joint-1] = angle
    return length


def stages(start, goal, axes):
    """A float denotes a fixed angle and an int denotes the index of a variable."""
    seq = [[float(a)] for a in start]
    for i, j in enumerate(axes):
        if not isinstance(j, int) or isinstance(j, bool) or not 1 <= j <= len(start):
            raise ValueError("Invalid joint")
        seq[j-1].append(i)
    for j, (a, b) in enumerate(zip(start, goal, strict=True)):
        if abs(a-b) > 1e-10 or len(seq[j]) > 1:
            seq[j].append(float(b))
    extra = sum(len(s)-1 for s in seq)-sum(abs(float(a)-b) > 1e-10 for a, b in zip(start, goal))
    if extra != 2 or len(axes) not in (1, 2):
        raise ValueError("Expected two active splits or one stationary excursion")
    return tuple(map(tuple, seq))


def minimum(seq, box):
    """Exact separable total variation minimum without obstacles, including x then y."""
    length = 0.
    for chain in seq:
        x = chain[0]
        for stage in chain[1:]:
            y = project(x, box[stage]) if isinstance(stage, int) else stage
            length += abs(y-x)
            x = y
    return length


def at(stage, point):
    return point[stage] if isinstance(stage, int) else stage


def interval(stage, box):
    return box[stage] if isinstance(stage, int) else (stage, stage)


def crossing(a, b, angle, point, box):
    """A common angle, or a range containing a witness on every sweep.

    If the contact angle is not mandatory, clamp it to each realization's
    closed sweep. The hull of these projections follows from monotonicity.
    """
    left, right = interval(a, box), interval(b, box)
    lo = min(left[0], right[0])
    hi = max(left[0], right[0])
    low = project(angle, (lo, hi))
    high = project(angle, (min(left[1], right[1]), max(left[1], right[1])))
    sampled = project(angle, sorted((at(a, point), at(b, point))))
    return sampled, (min(low, sampled), max(high, sampled))


def obstructed(arc, q, ranges):
    """Sufficient whole-box obstruction at one (possibly moving) witness per sweep."""
    d = arc.d
    d.qpos[:] = np.deg2rad(q)
    arc.arm.check_position(d)
    if not d.ncon:
        return False
    if not ranges:
        return True
    if len(ranges) == 1:
        j, domain = ranges[0]
        cuts, _ = arc._cuts(j, q[j], domain)
        if any(a <= domain[0] and b >= domain[1] for a, b in cuts):
            return True
        # _cuts returns the first usable witness. Deeper contacts in the
        # same pose may cover this cell even if the first contact is shallow.

    # Fix the more proximal solid's frame. Rotate the downstream witness
    # in proximal-to-distal order. Each earlier rotation moves both the
    # point and all later axes rigidly, preserving their relative radius.
    for hit in d.contact:
        a, b = sorted(map(int, hit.geom), key=arc.owner.__getitem__, reverse=True)
        if hit.dist >= -EPS or arc.owner[a] < 0:
            continue
        moving = [(j, bounds) for j, bounds in ranges if arc.owner[b] < j <= arc.owner[a]]
        if not moving:
            return True
        p, r = arc._ball(a, hit.pos.tolist())
        if r < 0:
            continue
        if b == arc.floor:
            overlap = r+d.geom_xpos[b, 2]-p[2]
        else:
            t, radius = arc._ball(b, hit.pos.tolist())
            if radius < 0:
                continue
            overlap = r+radius-dist(p, t)
        motion = 0.
        for j, (lo, hi) in moving:
            radius = hypot(*cross(d.xaxis[j], sub(p, d.xanchor[j])))
            offset = min(180., max(abs(lo-q[j]), abs(hi-q[j])))
            motion += 2*sin(.5*radians(offset))*radius
        if overlap > motion+EPS:
            return True
    return False


@dataclass(frozen=True)
class Route:
    path: tuple
    uncertain: frozenset


class BoxSearch:
    """Branch and bound over a fixed sequence or its full interleaving DAG."""

    def __init__(self, arc, goal, axes, *, order=None, incumbent=None):
        self.arc = arc
        self.arm = arc.arm
        self.start = tuple(map(float, self.arm.degrees))
        self.goal = tuple(map(float, goal))
        self.axes = tuple(axes)
        self.seq = stages(self.start, self.goal, self.axes)
        self.end = tuple(len(s)-1 for s in self.seq)
        self.root = (0,)*len(self.seq)
        self.order = tuple(order) if order is not None else None
        self.preferred = self.order or tuple(j for j, _ in incumbent or ())
        if self.preferred and (any(not isinstance(j, int) or isinstance(j, bool) for j in self.preferred)
                or len(self.preferred) != sum(self.end) or
                tuple(self.preferred.count(i+1) for i in range(len(self.end))) != self.end):
            raise ValueError("Order does not match requested joint multiplicities")
        if self.order == ():
            raise ValueError("Empty command order")
        for j, t in enumerate(self.goal, 1):
            self.arm._validate(j, t)
        self.best = None
        self.upper = inf
        self.cache = {}
        self.verdicts = {}
        self.stats = dict(cells=0, rejected=0, unresolved=0, pruned=0, updates=0, refinements=0,
                          transitions=0, blocked=0, two_dimensional=0)
        if incumbent is not None:
            self.seed(incumbent)

    def seed(self, path):
        # Check the supplied upper bound even if a caller read it from a log.
        if len(path) != sum(self.end):
            raise ValueError("Wrong incumbent length")
        q = self.arm.data.qpos.copy()
        progress = list(self.root)
        for i, (joint, t) in enumerate(path):
            if not 1 <= joint <= len(q) or (self.order and self.order[i] != joint):
                raise ValueError("Wrong incumbent order")
            j = joint-1
            progress[j] += 1
            if progress[j] > self.end[j] or not self.arc.check(q, joint, t).free:
                raise ValueError("Infeasible incumbent")
            q[j] = radians(t)
            if progress[j] == self.end[j] and t != self.goal[j]:
                raise ValueError("Wrong incumbent endpoint")
        if tuple(progress) != self.end:
            raise ValueError("Incomplete incumbent")
        self.best = tuple((j, float(t)) for j, t in path)
        self.upper = travel(self.start, path)

    def edge(self, pose, j, dest, point, box):
        """Return None for a blocked edge, empty set for free at the probe."""
        q = tuple(at(s, point) for s in pose)
        t = at(dest, point)
        variables = frozenset(s for s in (*pose, dest) if isinstance(s, int))
        key = q, j, t
        region = key, tuple((h, box[s]) for h, s in enumerate((*pose, dest))
                            if isinstance(s, int))
        if region in self.verdicts:
            return self.verdicts[region]
        if key not in self.cache:
            self.cache[key] = self.arc.check(np.deg2rad(q), j+1, t)
        hit = self.cache[key]
        if hit.free:
            return frozenset()
        if hit.status in ("contact", "blocked"):
            # Include endpoint witnesses and interior samples. Extra samples
            # may prove obstruction, but never certify freedom.
            probes = [hit.angle, q[j], t]
            if variables and max(box[i][1]-box[i][0] for i in variables) < 5.:
                probes.extend(q[j]+(t-q[j])*f/8 for f in (2, 6, 1, 3, 5, 7))
            for angle in dict.fromkeys(probes):
                witness = list(q)
                witness[j], sweep = crossing(pose[j], dest, angle, point, box)
                ranges = [(h, box[s]) for h, s in enumerate(pose) if h != j and isinstance(s, int)]
                if sweep[0] < sweep[1]:
                    ranges.append((j, sweep))
                if obstructed(self.arc, witness, ranges):
                    self.stats["blocked"] += 1
                    self.stats["two_dimensional"] += int(len(ranges) == 2)
                    self.verdicts[region] = None
                    return None
        # Unknown arcs can never support an exclusion or a feasible path.
        return variables or frozenset(range(len(box)))

    def route(self, point, box, dead, banned):
        """Propagate reachability, retaining uncertain edges for the lower bound.

        Children inherit only whole-cell cuts and states that provably cannot
        reach the end. Probe failures alone are never inherited.
        """
        @lru_cache(None)
        def visit(state):
            if state == self.end:
                return Route((), frozenset())
            i = sum(state)
            pose = tuple(s[n] for s, n in zip(self.seq, state))
            if self.order:
                choices = [self.order[i]-1]
            else:
                choices = [j for j, n in enumerate(state) if n < self.end[j]]
                if self.preferred:
                    choices.sort(key=lambda j: j+1 != self.preferred[i])
            possible = None
            for j in choices:
                self.stats["transitions"] += 1
                nxt = state[:j]+(state[j]+1,)+state[j+1:]
                if nxt in dead or (state, j) in banned:
                    continue
                dest = self.seq[j][nxt[j]]
                uncertain = self.edge(pose, j, dest, point, box)
                if uncertain is None:
                    banned.add((state, j))
                    continue
                if possible is not None and uncertain:
                    continue
                tail = visit(nxt)
                if tail is None:
                    continue
                result = Route(((j+1, at(dest, point)),)+tail.path, uncertain or tail.uncertain)
                if not result.uncertain:
                    return result
                if possible is None:
                    possible = result
            if possible is None:
                dead.add(state)
            return possible

        try:
            return visit(self.root)
        finally:
            visit.cache_clear()

    def refine(self, path, epsilon):
        """Improve only the upper bound. Failed probes discard no intervals."""
        path = list(path)
        for i, (joint, angle) in enumerate(path):
            following = next((t for j, t in path[i+1:] if j == joint), None)
            if following is None:
                continue
            previous = next((t for j, t in reversed(path[:i]) if j == joint),
                            self.start[joint-1])
            near = project(angle, sorted((previous, following)))
            far = angle
            for _ in range(12):
                if abs(far-near) < epsilon/16:
                    break
                t = .5*(near+far)
                candidate = path.copy()
                candidate[i] = (joint, t)
                self.stats["refinements"] += 1
                pose = list(self.start)
                for j, target in candidate:
                    key = tuple(pose), j-1, target
                    if key not in self.cache:
                        self.cache[key] = self.arc.check(np.deg2rad(pose), j, target)
                    if not self.cache[key].free:
                        near = t
                        break
                    pose[j-1] = target
                else:
                    if self.arm.meter:
                        self.arm.meter.tick()
                    path = candidate
                    far = t
                    self.best, self.upper = tuple(path), travel(self.start, path)

    def run(self, *, epsilon=.5, width=.002, max_cells=5000, refine=True):
        if not (isfinite(epsilon) and epsilon > 0 and isfinite(width) and width > 0 and max_cells > 0):
            raise ValueError("Expected positive tolerances and cell limit")
        # Any excursion outside the direct span costs twice its distance.
        base = sum(abs(a-b) for a, b in zip(self.start, self.goal))
        pad = max(0., (self.upper-base)/2)+1e-9
        root = []
        for joint in self.axes:
            j = joint-1
            a, b = sorted((self.start[j], self.goal[j]))
            lo, hi = map(float, self.arm.limits[j])
            root.append((max(a-pad, lo), min(b+pad, hi)))
        serial = count()
        queue = []
        pending = inf

        def push(box, dead, banned):
            nonlocal pending
            low = minimum(self.seq, box)
            if low >= self.upper-epsilon and self.best is not None:
                self.stats["pruned"] += 1
                pending = min(pending, low)
            else:
                heapq.heappush(queue, (low, next(serial), box, dead, banned))

        push(tuple(root), set(), set())
        stop = "finished"
        while queue:
            # Keep the parent live until its entire probe finishes, even on timeout.
            low, _, box, dead, banned = queue[0]
            if self.best is not None and low >= self.upper-epsilon:
                break
            if self.stats["cells"] >= max_cells:
                stop = "cells"
                break
            point = tuple((lo+hi)*.5 for lo, hi in box)
            try:
                if self.arm.meter:
                    self.arm.meter.expand()
                route = self.route(point, box, dead, banned)
                if self.arm.meter:
                    self.arm.meter.tick()
                if route is not None and not route.uncertain:
                    value = travel(self.start, route.path)
                    if value < self.upper:
                        self.best, self.upper = route.path, value
                        self.stats["updates"] += 1
                        if refine:
                            self.refine(route.path, epsilon)
            except Exhausted as exc:
                stop = str(exc)
                break
            heapq.heappop(queue)
            self.stats["cells"] += 1
            if route is None:
                self.stats["rejected"] += 1
                continue
            if low >= self.upper-epsilon:
                pending = min(pending, low)
                continue
            available = [i for i, (a, b) in enumerate(box) if b-a > width and a < point[i] < b]
            if not available:
                pending = min(pending, low)
                self.stats["unresolved"] += 1
                continue
            k = max(available, key=lambda i: (i in route.uncertain, box[i][1]-box[i][0]))
            a, b = box[k]
            push(box[:k]+((a, point[k]),)+box[k+1:], dead.copy(), banned.copy())
            push(box[:k]+((point[k], b),)+box[k+1:], dead, banned)
        lower = min(self.upper, pending, queue[0][0] if queue else inf)
        gap = self.upper-lower if self.best is not None else None
        if gap is not None and gap <= epsilon+1e-10:
            stop = "bounded"
        elif stop == "finished":
            stop = "excluded" if lower == inf else "unresolved"
        return dict(stop=stop, lower_deg=lower if lower < inf else None,
                    upper_deg=self.upper if self.best is not None else None,
                    gap_deg=gap, path=self.best, **self.stats)
