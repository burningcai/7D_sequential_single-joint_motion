"""Mann, Damti & Zarrouk (2019) adaptation for bounded spatial arms, DOI 10.1177/1729881419831586."""
from heapq import heappop, heappush
from math import radians
from itertools import count

import numpy as np

from .baselines import Exhausted
from .optimize185 import cost, waypoints

SAMPLES = 12
MAX_DEPTH = 4
MAX_EXPANSIONS = 48
COMPLETE = 3


def merge(start, path):
    """A single monotone sweep is contained in the union of adjacent same-axis sweeps."""
    stack = []
    q = list(start)
    for j, x in path:
        a = q[j-1]
        if a == x:
            continue
        if stack and stack[-1][0] == j:
            _, a, _ = stack.pop()
        if a != x:
            stack.append((j, a, x))
        q[j-1] = x
    return [(j, x) for j, _, x in stack]


def realign(start, path, rng, free, publish):
    """Eqs. 14–18: move one segment across a neighbor, rechecking BOTH new edges."""
    path = merge(start, path)
    seen = {tuple(path)}
    while True:
        moved = False
        for j in range(1, len(start)+1):
            k = 0
            while True:
                positions = [i for i, cmd in enumerate(path) if cmd[0] == j]
                if k+1 >= len(positions):
                    break
                left, right = positions[k:k+2]
                points = waypoints(start, path)
                a = abs(path[left][1]-points[left][j-1])
                b = abs(path[right][1]-points[right][j-1])
                i = left if rng.random() < b/(a+b) else right-1
                trial = path.copy()
                trial[i], trial[i+1] = trial[i+1], trial[i]
                candidate = merge(start, trial)
                if tuple(candidate) not in seen:
                    q = points[i].copy()
                    if free(q, trial[i]):
                        axis, x = trial[i]
                        q[axis-1] = x
                        if free(q, trial[i+1]):
                            path = candidate
                            seen.add(tuple(path))
                            moved = True
                            publish(path)
                            if len(path) < len(trial):
                                k = max(0, k-1)
                                continue
                k += 1
        if not moved:
            return path


def gap(points):
    """Largest consecutive run of free samples, plus the last free before first hit."""
    best, run, last, hit = [], [], 0., 1.
    for t, blocked in points:
        if blocked:
            hit = min(hit, t)
            run = []
        else:
            if t < hit:
                last = t
            run.append(t)
            if len(run) > len(best):
                best = run
    return (sum(best)/len(best) if best else None), last, hit


class Fractal:
    """Generate a Manhattan path-let, then replace each obstructed edge recursively."""

    def __init__(self, arc, target, rng):
        self.arc, self.rng = arc, rng
        self.arm = arm = arc.arm
        self.start, self.limits = arm.degrees, arm.limits
        self.goal = np.where(abs(self.start-target) > 1e-10, target, self.start)
        if arm.meter is None or arm.meter.ms is None or not 0 < arm.meter.ms < np.inf:
            raise ValueError("A finite positive time budget is required")
        self.meter = arm.meter
        self.first_ms = self.best_ms = self.best = self.raw = None
        self.key = (np.inf, np.inf)
        self.restarts = self.children = self.shifts = self.solutions = 0
        self.data = arc.d
        self.data.mocap_pos[:] = arm.data.mocap_pos
        self.data.mocap_quat[:] = arm.data.mocap_quat

    def free(self, q, command):
        return self.arc.can_execute_from(np.deg2rad(q), *command)

    def sample(self, q, i, end):
        data = self.data
        data.qpos[:] = np.deg2rad(q)
        delta = end-q[i]
        points = []
        for t in sorted(self.rng.random(SAMPLES).tolist())+[1.]:
            data.qpos[i] = radians(q[i]+t*delta)
            self.arm.check_position(data)
            points.append((t, bool(data.ncon)))
        return points

    def segment(self, q, i, end, explore):
        points = self.sample(q, i, end)
        fraction = 1.
        if explore:
            fraction, last, hit = gap(points)
            if hit <= .1:
                opposite = self.limits[i, int(end < q[i])]
                if opposite != q[i] and gap(self.sample(q, i, opposite))[2] <= .1:
                    fraction = last
            if not fraction:
                return None
        elif points[-1][1]:
            return None  # replacement segments must have collision-free endpoints
        x = float(q[i]+fraction*(end-q[i])) if explore else float(end)
        if abs(x-q[i]) < 1e-10:
            return None
        if explore:
            # A sample centroid can lie in an unsampled sliver of contact.
            self.data.qpos[i] = radians(x)
            self.arm.check_position(self.data)
            if self.data.ncon:
                return None
        tested = [bad for t, bad in points if t <= fraction]
        return (i+1, x), sum(tested)/max(1, len(tested))

    def choices(self, q, goal, path, parent):
        # At a child the first move must leave the parent's line. An
        # unchanged coordinate has no preferred sign, so try both signs.
        explore = len(path) < len(q) if parent is None else not path
        avoid = path[-1][0] if path else parent
        scale = 180. if parent is None else abs(goal[parent-1]-q[parent-1])
        options = []
        for i, delta in enumerate(goal-q):
            if i+1 == avoid:
                continue
            if parent and not path:
                ends = (max(self.limits[i, 0], q[i]-scale), min(self.limits[i, 1], q[i]+scale))
            elif delta == 0:
                continue
            elif explore:
                ends = (np.clip(q[i]+np.sign(delta)*scale, *self.limits[i]),)
            else:
                ends = (goal[i],)
            for end in ends:
                if abs(end-q[i]) > 1e-10:
                    candidate = self.segment(q, i, end, explore)
                    if candidate:
                        options.append(candidate)
        if options:
            lowest = min(p for _, p in options)
            yield from (c for c in options if c[1] == lowest)

    def pathlet(self, start, goal, parent):
        # If only one axis differs, there is no legal second exploratory
        # direction. Try its full edge and let route() repair a blocked sweep.
        if parent is None:
            axes = np.flatnonzero(start != goal)
            if len(axes) == 1:
                j = int(axes[0])
                return [(j+1, float(goal[j]))]
        # Length-weighted collision fraction (Eq. 10), deeper paths win ties.
        seq = count()
        queue = [(0., 0, 0., next(seq), start, [], 0.)]
        complete = []
        for _ in range(MAX_EXPANSIONS):
            if not queue:
                break
            self.meter.expand()
            rate, _, _, _, q, path, length = heappop(queue)
            if np.array_equal(q, goal):
                complete.append((rate, length, path))
                if rate == 0. or len(complete) == COMPLETE:
                    break
                continue
            for cmd, p in self.choices(q, goal, path, parent):
                j, x = cmd
                step = abs(x-q[j-1])
                dest = q.copy()
                dest[j-1] = x
                new = (length*rate+step*p)/(length+step)
                heappush(queue, (new, -len(path)-1, self.rng.random(), next(seq),
                                 dest, path+[cmd], length+step))
        return min(complete)[2] if complete else None

    def route(self, start, goal, parent=None, depth=0):
        path = self.pathlet(start, goal, parent)
        if path is None:
            return None
        q, result = start.copy(), []
        for cmd in path:
            j, x = cmd
            if self.free(q, cmd):
                result.append(cmd)
            else:
                if depth >= MAX_DEPTH:
                    return None
                dest = q.copy()
                dest[j-1] = x
                self.children += 1
                detour = self.route(q, dest, j, depth+1)
                if detour is None:
                    return None
                result.extend(detour)
            q[j-1] = x
        return merge(start, result)

    def accept(self, path):
        key = cost(self.start, path)
        if len(path) <= 32 and key < self.key:
            stamp = self.meter.elapsed
            if stamp <= self.meter.ms:
                if self.first_ms is None:
                    self.first_ms = stamp
                self.best_ms, self.best, self.key = stamp, path.copy(), key
                self.raw = self.before

    def shifted(self, path):
        self.meter.tick()
        self.shifts += 1
        self.accept(path)

    def run(self):
        try:
            while True:
                self.meter.tick()
                self.restarts += 1
                path = self.route(self.start, self.goal)
                if path is None:
                    continue
                self.solutions += 1
                self.before = path
                self.accept(path)
                realign(self.start, path, self.rng, self.free, self.shifted)
                if self.best is not None and len(self.best) == np.count_nonzero(self.start != self.goal):
                    self.stop = "direct"
                    break
        except Exhausted as exc:
            self.stop = str(exc)
        return self.best
