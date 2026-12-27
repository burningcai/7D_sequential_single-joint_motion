"""Single temporary angle between two monotone subsets of a fixed IK task."""
from collections import defaultdict
from math import radians

import mujoco as mj
import numpy as np

from .baselines import OFFSETS, Exhausted
from .intervals import reachable


def indices(mask):
    while mask:
        bit = mask & -mask
        yield bit.bit_length()-1
        mask ^= bit


def excess(x, a, b):
    return 2*max(0., min(a, b)-x, x-max(a, b))


def candidates(a, b, lo, hi):
    """Try monotone splits, then deviations from both ends of the direct range."""
    start, stop = sorted((a, b))
    left, right = max(start, lo), min(stop, hi)
    if left <= right:
        for f in (.5, .25, .75):
            yield left+(right-left)*f
    for step in (12., 35., 65.):
        for x in (start-step, stop+step):
            if lo <= x <= hi:
                yield x
    for l, r in ((lo, min(hi, start)), (max(lo, stop), hi)):
        if l < r:
            yield (l+r)*.5
            yield l+.1*(r-l)
            yield l+.9*(r-l)


class YieldSearch:
    """One search instance per scene and endpoint. Never mutates the live arm."""
    def __init__(self, checker, target, *, first_only=False, fixed=False, layers=True):
        self.arc = checker
        self.arm = checker.arm
        self.start = self.arm.degrees
        self.goal = np.asarray(target, float).copy()
        if self.goal.shape != self.start.shape:
            raise ValueError(f"Expected {self.start.size} goal angles")
        for j, t in enumerate(self.goal):
            self.arm._validate(j+1, t)
        self.active = sum(1 << j for j in range(self.start.size) if abs(self.goal[j]-self.start[j]) > 1e-10)
        self.first_only, self.fixed = first_only, fixed
        self.use_layers = layers
        self.bits = list(indices(self.active))
        self.poses = {}
        self.components = {}
        self.best = None
        self.key = None
        self.move = None
        self.stop = None
        self.trials = self.bridges = 0
        self.first_ms = None
        self.meter = self.arm.meter
        self.layers = 0
        self.probe = mj.MjData(self.arm.model)
        self.probe.mocap_pos[:] = self.arm.data.mocap_pos
        self.probe.mocap_quat[:] = self.arm.data.mocap_quat

    def layer(self, forward, backward, j, x):
        """Search every insertion and return time sharing a single temporary angle.

        First remove vertices in contact, then check arcs in reverse topological
        order. A failed arc cannot be reused by any path in this layer.
        """
        bit = 1 << j
        self.layers += 1
        poses = {}
        for mask in range(self.active+1):
            if mask & (bit | ~self.active):
                continue
            q = self.probe.qpos
            q[:] = self.pose(mask)
            q[j] = radians(x)
            self.arm.check_position(self.probe)
            if not self.probe.ncon:
                if (mask in forward and (not self.first_only or not mask)
                        or any(mask ^ (1 << k) in poses for k in indices(mask))):
                    poses[mask] = q.copy()
        # Work backwards from all possible return points in the layer DAG.
        # Edges are only evaluated when their destination can reach the goal.
        suffix = {}
        for mask in reversed(poses):
            if self.meter:
                self.meter.expand()
            q = poses[mask]
            finish = j+1, float(self.goal[j])
            if (mask | bit) in backward and self.arc.can_execute_from(q, *finish):
                suffix[mask] = ([finish], mask | bit)
                if mask not in forward or (self.first_only and mask):
                    continue
            for k in indices(self.active ^ mask ^ bit):
                child = mask | (1 << k)
                if child not in suffix:
                    continue
                cmd = k+1, float(self.goal[k])
                if not self.arc.can_execute_from(q, *cmd):
                    continue
                tail, b = suffix[child]
                mid = [cmd]+tail
                if mask in forward and (not self.first_only or mask == 0):
                    if self.arc.can_execute_from(self.pose(mask), j+1, x):
                        return mask, b, mid
                suffix[mask] = mid, b
                break
        return None

    def wide_search(self, forward, backward):
        for step in (OFFSETS if self.fixed else (0, 35, -35, 15, -15, 60, -60)):
            for j in self.bits:
                a, z = float(self.start[j]), float(self.goal[j])
                x = a+step if step else (a+z)*.5
                lo, hi = self.arm.limits[j]
                if not lo <= x <= hi or min(abs(x-a), abs(x-z)) < 1e-8:
                    continue
                result = self.layer(forward, backward, j, x)
                if result is not None:
                    s, b, mid = result
                    self.accept_bridge(forward, backward, s, b, j, x, mid)
                    if not self.fixed and self.move["extra_deg"] > 0:
                        self.refine(forward, backward, s, b, j, x)
                    return

    def accept_bridge(self, forward, backward, s, b, j, x, mid):
        self.accept(forward[s]+[(j+1, x)]+mid+backward[b],
                    dict(joint=j+1, angle=x, insert=len(forward[s])+1,
                         restore=len(forward[s])+len(mid)+1,
                         extra_deg=float(excess(x, self.start[j], self.goal[j]))))

    def refine(self, forward, backward, s, b, j, x):
        # Local improvement only. Feasibility need not be monotone.
        near = float(np.clip(x, *sorted((self.start[j], self.goal[j]))))
        for _ in range(6):
            if abs(x-near) < .001:
                break
            angle = (x+near)*.5
            self.trials += 1
            mid = self.crossing(s, b, j, angle)
            if mid is not None:
                self.accept_bridge(forward, backward, s, b, j, angle, mid)
                x = angle
            else:
                near = angle

    def pose(self, mask):
        if mask not in self.poses:
            self.poses[mask] = np.deg2rad([b if mask & (1 << j) else a
                                          for j, (a, b) in enumerate(zip(self.start, self.goal))])
        return self.poses[mask]

    def subsets(self, reverse=False):
        # In reverse, store forward-checked suffixes. No assumption about
        # direction symmetry of a numerical edge checker is required.
        paths = {}

        def visit(mask, path):
            paths[mask] = path
            if self.meter:
                self.meter.expand()
            if not reverse and mask == self.active:
                return True
            for j in indices(mask if reverse else self.active ^ mask):
                other = mask ^ (1 << j)
                if other in paths:
                    continue
                cmd = (j+1, float(self.goal[j]))
                if self.arc.can_execute_from(self.pose(other if reverse else mask), *cmd):
                    if visit(other, [cmd]+path if reverse else path+[cmd]):
                        return True
            return False

        visit(self.active if reverse else 0, [])
        return paths

    def component(self, mask, j):
        key = mask, j
        if key not in self.components:
            cells = self.arc.intervals(self.pose(mask), j+1)
            x = self.goal[j] if mask & (1 << j) else self.start[j]
            self.components[key] = reachable(cells, x)
        return self.components[key]

    def connectors(self, forward, backward):
        # Round-robin over joint choices and sets of intervening movements.
        groups = defaultdict(list)
        for s in ([0] if self.first_only else forward):
            for b in backward:
                if s & ~b:
                    continue
                missing = b ^ s
                if missing.bit_count() < 2:
                    continue
                for j in indices(missing):
                    groups[j, missing].append((s, b, j))
        # Prioritize short bridges but vary both timing and temporary axis.
        queue = []
        for (j, missing), pairs in groups.items():
            pairs.sort(key=lambda p: (abs(p[0].bit_count()+p[1].bit_count()-len(self.bits)), p[0]))
            for i, triple in enumerate(pairs):
                queue.append((i+2*(missing.bit_count()-2), j, triple))
        for _, _, triple in sorted(queue):
            yield triple

    def crossing(self, s, b, j, x):
        """Hold j at x, permute intervening moves, then restore j."""
        end = b ^ (1 << j)
        failed = set()
        finish = (j+1, float(self.goal[j]))
        if not self.arc.can_execute_from(self.pose(s), j+1, x):
            return None
        q = self.pose(end).copy()
        q[j] = radians(x)
        if not self.arc.can_execute_from(q, *finish):
            return None

        def visit(mask):
            if mask == end:
                return [finish]
            if mask in failed:
                return None
            failed.add(mask)
            if self.meter:
                self.meter.expand()
            q = self.pose(mask).copy()
            q[j] = radians(x)
            for k in indices(end ^ mask):
                cmd = k+1, float(self.goal[k])
                if self.arc.can_execute_from(q, *cmd):
                    tail = visit(mask | (1 << k))
                    if tail is not None:
                        return [cmd]+tail
            return None

        return visit(s)

    def accept(self, path, move=None):
        q = self.start.copy()
        length = 0.
        for i, t in path:
            length += abs(t-q[i-1])
            q[i-1] = t
        if self.meter:
            self.meter.tick()
        key = len(path), float(length)
        if self.key is None or key < self.key:
            if self.best is None and self.meter:
                self.first_ms = self.meter.elapsed
            self.key, self.best, self.move = key, path, move

    def search(self):
        forward = self.subsets()
        if self.active in forward:
            self.accept(forward[self.active])
            return "direct"
        backward = self.subsets(reverse=True)
        best_extra = float("inf")
        for s, b, j in self.connectors(forward, backward):
            if self.meter:
                self.meter.tick()
            self.bridges += 1
            if self.use_layers and self.bridges == 9 and self.best is None:
                self.wide_search(forward, backward)
                if self.best:
                    best_extra = self.move["extra_deg"]
                    if best_extra == 0.:
                        return "monotone_split"
            a, z = float(self.start[j]), float(self.goal[j])
            if self.fixed:
                lo, hi = self.arm.limits[j]
                angles = (a+d for d in OFFSETS)
            else:
                outgoing = self.component(s, j)
                incoming = self.component(b, j)
                if not outgoing or not incoming:
                    continue
                lo, hi = max(outgoing.lo, incoming.lo), min(outgoing.hi, incoming.hi)
                if lo > hi:
                    continue
                angles = candidates(a, z, lo, hi)

            def attempt(x):
                nonlocal best_extra
                extra = excess(x, a, z)
                if (not lo <= x <= hi or min(abs(x-a), abs(x-z)) < 1e-8
                        or extra >= best_extra):
                    return False
                self.trials += 1
                mid = self.crossing(s, b, j, x)
                if mid is None:
                    return False
                self.accept_bridge(forward, backward, s, b, j, x, mid)
                best_extra = extra
                return True

            for x in angles:
                if attempt(x):
                    if not self.fixed and best_extra:
                        self.refine(forward, backward, s, b, j, x)
                        best_extra = self.move["extra_deg"]
                    if best_extra == 0.:
                        return "monotone_split"
        return "enumerated"

    def run(self):
        try:
            self.stop = self.search()
        except Exhausted as exc:
            self.stop = str(exc)
        return self.best
