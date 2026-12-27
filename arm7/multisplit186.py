"""Two extra commands between directly reachable prefix and suffix subsets."""
from itertools import product
from math import degrees, radians

from .baselines import Exhausted
from .propagate15 import Propagation
from .yield14 import indices


def interior_orders(mask, first, last):
    """Middle permutation, avoiding two adjacent commands on the same joint."""
    def visit(left, order):
        if not left:
            yield order
            return
        for j in indices(left):
            if (not order and j == first) or (left == 1 << j and j == last):
                continue
            yield from visit(left ^ (1 << j), order+(j,))
    yield from visit(mask, ())


def angles(a, b, limits):
    lo, hi = limits
    values = [(a+b)*.5, a-20, a+20, a-45, a+45, a-75, a+75,
              (3*a+b)*.25, (a+3*b)*.25, a-10, a+10, a-110, a+110]
    return list(dict.fromkeys(float(x) for x in values
                              if lo <= x <= hi and min(abs(x-a), abs(x-b)) > 1e-8))


class DoubleBridge:
    """Route a pair of temporary commands through one gap in the subset graph."""

    def __init__(self, search):
        self.p = search
        self.arc = search.arc
        self.arm = search.arm
        self.edges = {}
        self.vertices = {}
        self.domains = [tuple(bounds) for bounds in self.arm.limits]
        # Vertex and swept-edge probes are sequential. Keep the contact data
        # for NativeArc._cuts instead of recomputing the same MuJoCo pose.
        self.arc.d.mocap_pos[:] = self.arm.data.mocap_pos
        self.arc.d.mocap_quat[:] = self.arm.data.mocap_quat
        self.cuts = {}
        self.barriers = {}
        self.skipped = self.attempts = self.refinements = 0

    def vertex(self, q, variable):
        key = q.tobytes()
        if key in self.vertices:
            return self.vertices[key]
        j = variable
        x = degrees(q[j])
        varying = (j, key[:q.itemsize*j]+key[q.itemsize*(j+1):])
        if varying in self.cuts and any(lo <= x <= hi for lo, hi in self.cuts[varying]):
            self.skipped += 1
            self.vertices[key] = False
            return False
        d = self.arc.d
        d.qpos[:] = q
        self.arm.check_position(d)
        ok = not d.ncon
        self.vertices[key] = ok
        if not ok:
            # Only reuse a band with every other joint fixed.
            cuts, _ = self.arc._cuts(j, x, self.domains[j])
            if cuts:
                self.cuts.setdefault(varying, []).extend(cuts)
        return ok

    def edge(self, q, j, t):
        key = q.tobytes(), j
        if (key, t) in self.edges:
            return self.edges[key, t]
        start = degrees(q[j])
        if key in self.barriers and any(min(start, t) <= w <= max(start, t)
                                        for w in self.barriers[key]):
            self.skipped += 1
            self.edges[key, t] = False
            return False
        hit = self.arc.check(q, j+1, t)
        if hit.status in ("contact", "blocked"):
            self.barriers.setdefault(key, []).append(hit.angle)
        self.edges[key, t] = hit.free
        return hit.free

    def windows(self):
        p = self.p
        by_gap = {}
        for s in p.forward:
            for b in p.backward:
                if s & ~b:
                    continue
                gap = b ^ s
                if gap:
                    by_gap.setdefault(gap, []).append((s, b))
        # Prefer short windows. Rotate through gap masks before alternative
        # placements of the same gap, without assuming any preferred axis.
        ranked = []
        for gap, positions in by_gap.items():
            size = gap.bit_count()
            for i, (s, b) in enumerate(sorted(positions)):
                ranked.append((size+2*i, size, gap, s, b))
        return sorted(ranked)

    def proposals(self, s, b, level):
        p = self.p
        gap = b ^ s
        bits = tuple(indices(gap))
        choices = []
        for j, k in product(bits, repeat=2):
            if j == k and len(bits) < 3:
                continue
            a = angles(p.start[j], p.goal[j], self.domains[j])
            z = angles(p.goal[k], p.start[k], self.domains[k])
            choices.append((j, k, a, z))
        for j in range(len(p.start)):
            if not gap & (1 << j):
                if ((p.forward[s] and p.forward[s][-1][0] == j+1)
                        or (p.backward[b] and p.backward[b][0][0] == j+1)):
                    continue
                fixed = p.goal[j] if s & (1 << j) else p.start[j]
                choices.append((j, j, angles(fixed, fixed, self.domains[j]), None))
        previous = {3: 0, 7: 3, 13: 7}[level]
        for j, k, a, z in choices:
            for i, x in enumerate(a[:level]):
                if z is None:
                    if i >= previous:
                        yield j, k, x, x
                    continue
                for h, y in enumerate(z[:level]):
                    if max(i, h) < previous or (j == k and abs(x-y) < 1e-8):
                        continue
                    yield j, k, x, y

    def try_angles(self, s, b, j, k, x, y):
        p = self.p
        self.attempts += 1
        q = p.pose(s).copy()
        q[j] = radians(x)
        if not self.vertex(q, j):
            return None
        end = p.pose(b).copy()
        end[k] = radians(y)
        if not self.vertex(end, k):
            return None
        goal = float(p.goal[k] if b & (1 << k) else p.start[k])
        for order in interior_orders(b ^ s, j, k):
            p.meter.tick()
            states = [(p.pose(s), j, x)]
            cur = q
            for h in order:
                t = y if h == k else float(p.goal[h])
                states.append((cur, h, t))
                cur = cur.copy()
                cur[h] = radians(t)
                variable = k if cur[k] == end[k] else j
                if not self.vertex(cur, variable):
                    break
            else:
                states.append((cur, k, goal))
                if all(self.edge(*args) for args in states):
                    return [(h+1, t) for _, h, t in states]
        return None

    def improve(self, s, b, j, k, x, y, path):
        p = self.p
        def save(middle):
            full = p.forward[s]+middle+p.backward[b]
            p.accept(full, None)
        save(path)
        held = not (b ^ s) & (1 << j)
        for axis in (0, 1):
            if held and axis:
                break
            a = float(p.goal[j] if s & (1 << j) else p.start[j])
            z = float(p.goal[k] if b & (1 << k) else p.start[k])
            if j == k:
                left, right = (a, a) if held else ((a, y) if axis == 0 else (x, z))
            else:
                h = k if axis else j
                left, right = p.start[h], p.goal[h]
            far = y if axis else x
            near = min(max(far, min(left, right)), max(left, right))
            for step in range(7):
                if abs(far-near) < .05:
                    break
                candidate = (near+far)*.5
                u, v = (candidate, candidate) if held else (
                    (x, candidate) if axis else (candidate, y))
                p.meter.tick()
                self.refinements += 1
                middle = self.try_angles(s, b, j, k, u, v)
                if middle is not None:
                    save(middle)
                    far = candidate
                    x, y = u, v
                else:
                    near = candidate

    def run(self):
        windows = self.windows()
        batches = []
        for rank, size, gap, s, b in windows:
            for level in (3, 7, 13):
                batches.append((rank+{3: 0, 7: 1, 13: 3}[level], level, gap, s, b))
        for _, level, _, s, b in sorted(batches):
            for j, k, x, y in self.proposals(s, b, level):
                self.p.meter.tick()
                path = self.try_angles(s, b, j, k, x, y)
                if path is not None:
                    self.improve(s, b, j, k, x, y, path)
                    return


class MultiSplit(Propagation):
    """Reserve part of the same deadline only when no single split was found."""
    def __init__(self, checker, target, *, share=.65):
        super().__init__(checker, target)
        if not 0 < share <= 1 or self.meter is None or self.meter.ms is None:
            raise ValueError("Expected a positive time budget and share in (0, 1]")
        self.share = share
        self.deadline = self.meter.ms
        self.double = None
        self.single_stop = None
        self.switch_ms = None

    def accept(self, path, move=None):
        super().accept(path, move)
        self.meter.ms = self.deadline

    def search(self):
        self.meter.ms = self.deadline*self.share
        try:
            self.single_stop = super().search()
        except Exhausted as exc:
            self.single_stop = str(exc)
        finally:
            self.meter.ms = self.deadline
        if self.best is not None or not hasattr(self, "backward"):
            return self.single_stop
        # A direct-path lower bound alone cannot certify two extra commands.
        self.count_min = False
        self.switch_ms = self.meter.elapsed
        self.double = DoubleBridge(self)
        try:
            self.double.run()
        except Exhausted:
            if self.best is None:
                raise
        return "double" if self.best is not None else "no_candidate"
