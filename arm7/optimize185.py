"""Anytime serial RRT-Connect with axis-aligned shortcutting and local refinement."""
import numpy as np

from .baselines import Exhausted, connect
from .compare13 import coalesce


def waypoints(start, path):
    points = [start.copy()]
    for j, t in path:
        q = points[-1].copy()
        q[j-1] = t
        points.append(q)
    return points


def cost(start, path):
    q = start.copy()
    travel = 0.
    for j, t in path:
        travel += abs(t-q[j-1])
        q[j-1] = t
    return len(path), float(travel)


class OptimizedConnect:
    """Keep the first tree connection, then improve under the very same timer."""

    def __init__(self, arc, target, rng):
        self.arc = arc
        self.arm = arc.arm
        self.meter = self.arm.meter
        self.start = self.arm.degrees
        self.goal = target
        # IK can change an inactive wrist by ~1e-14 degrees. Match the
        # active-joint convention of YieldSearch without altering the RRT seed.
        self.canonical = np.where(abs(self.start-target) > 1e-10, target, self.start)
        self.rng = rng
        self.first = self.best = self.first_ms = self.stop = None
        self.first_checks = self.first_nodes = self.first_queries = None
        self.key = (float("inf"), float("inf"))
        self.connections = self.trees = self.improvements = self.shortcuts = self.tweaks = 0
        self.cache = {}
        self.seen = set()
        self.direct_blocked = False
        self.base = float(np.abs(self.start-target).sum())
        self.changed = int(np.count_nonzero(self.start != self.canonical))

    def free(self, q, command):
        key = (q.tobytes(), command)
        if key not in self.cache:
            self.cache[key] = self.arc.can_execute_from(np.deg2rad(q), *command)
        return self.cache[key]

    def accept(self, path):
        candidate = coalesce(self.start, path)
        key = cost(self.start, candidate)
        self.meter.tick()
        if key < self.key:
            if self.first is None:
                self.first_ms = self.meter.elapsed
                self.first = candidate
                self.first_checks = self.meter.checks
                self.first_nodes = self.meter.nodes
                self.first_queries = self.arc.queries
            else:
                self.improvements += 1
            self.best, self.key = candidate, key
        return candidate

    def shortcut(self, start, end):
        """Try all direct orders between two waypoints, caching failed subsets."""
        active = tuple(int(j) for j in np.flatnonzero(start != end))
        seen = set()

        def visit(q, remaining):
            if not remaining:
                return []
            self.meter.expand()
            if remaining in seen:
                return None
            seen.add(remaining)
            for j in remaining:
                cmd = (j+1, float(end[j]))
                if self.free(q, cmd):
                    child = q.copy()
                    child[j] = end[j]
                    suffix = visit(child, tuple(k for k in remaining if k != j))
                    if suffix is not None:
                        return [cmd]+suffix
            return None

        return visit(start, active)

    def shorten(self, path):
        # Largest reducible windows first. A replacement ends at the exact
        # original waypoint, so no new transitions outside the window arise.
        while len(path) > self.changed:
            points = waypoints(self.start, path)
            for width in range(len(path), 1, -1):
                for i in range(len(path)-width+1):
                    self.meter.tick()
                    j = i+width
                    whole = width == len(path)
                    if whole and self.direct_blocked:
                        continue
                    end = self.canonical if whole else points[j]
                    if np.count_nonzero(points[i] != end) >= width:
                        continue
                    self.shortcuts += 1
                    before = self.arc.unknown
                    segment = self.shortcut(points[i], end)
                    if segment is not None:
                        path = self.accept(path[:i]+segment+path[j:])
                        break
                    if whole and self.arc.unknown == before:
                        self.direct_blocked = True
                else:
                    continue
                break
            else:
                break
            if self.direct_blocked and len(path) == self.changed+1:
                break
        return path

    def refine(self, path):
        """Pull a repeated joint's waypoint toward its neighbours' interval."""
        for i, (joint, angle) in enumerate(path):
            self.meter.tick()
            k = next((t for t in range(i+1, len(path)) if path[t][0] == joint), None)
            if k is None:
                continue
            pose = waypoints(self.start, path[:i])[-1]
            near = float(np.clip(angle, *sorted((pose[joint-1], path[k][1]))))
            far = angle
            for step in range(10):
                if abs(near-far) < .01:
                    break
                proposal = near if step == 0 else (near+far)*.5
                self.tweaks += 1
                segment = [(joint, proposal)]+path[i+1:k+1]
                q = pose.copy()
                for cmd in segment:
                    if not self.free(q, cmd):
                        near = proposal
                        break
                    q[cmd[0]-1] = cmd[1]
                else:
                    far = proposal
                    revised = self.accept(path[:i]+segment+path[k+1:])
                    if len(revised) < len(path):
                        return self.refine(self.shorten(revised))
                    path = revised
        return path

    def run(self):
        if self.meter is None or self.meter.ms is None:
            raise ValueError("Anytime search requires a time budget")
        try:
            while True:
                self.meter.tick()
                self.trees += 1
                raw = connect(self.arm, self.goal, self.rng, edge_check=self.arc.can_execute_from,
                              random_start=self.trees > 1)
                if raw is None:
                    continue
                self.connections += 1
                path = self.accept(raw)
                key = tuple(path)
                if key not in self.seen:
                    self.seen.add(key)
                    self.refine(self.shorten(path))
                if (self.key[0] == self.changed+int(self.direct_blocked)
                        and self.key[1] <= self.base+1e-8):
                    self.stop = "lower_bound"
                    break
        except Exhausted as exc:
            self.stop = str(exc)
        return self.best
