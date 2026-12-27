"""Offline continuous endpoint boxes for at most three sequential hinge commands."""
from itertools import combinations
from math import inf

import numpy as np

from .boxes187 import BoxSearch, at, interval, obstructed
from .sparse1811 import PAD, TOLERANCE


def dot(x, y):
    return np.einsum("...k,...k->...", x, y)


def norm(x):
    return np.sqrt(dot(x, x))


class Geometry:
    """Forward kinematics from world hinge axes at the start. Angles in degrees."""

    def __init__(self, arm, audit=None):
        self.audit = audit
        self.start = arm.degrees
        self.origins = arm.data.xanchor.copy()
        self.axes = arm.data.xaxis.copy()
        self.tcp, self.goal = arm.tcp, arm.goal
        self.limits = arm.limits.copy()

    def evaluate(self, axes, points):
        """Compose rotations distal to proximal. Jacobian columns are per radian."""
        delta = np.deg2rad(points-self.start[axes])
        p = np.broadcast_to(self.tcp, (len(axes), 3))
        columns = []
        for s in reversed(range(axes.shape[1])):
            ids = axes[:, s]
            u = self.axes[ids]
            c, t = np.cos(delta[:, s, None]), np.sin(delta[:, s, None])
            for k, v in enumerate(columns):
                columns[k] = c*v+t*np.cross(u, v)+(1-c)*dot(v, u)[:, None]*u
            tangent = np.cross(u, p-self.origins[ids])
            inward = np.cross(u, tangent)
            p = p+t*tangent+(1-c)*inward
            columns.append(c*tangent+t*inward)
        return p, np.stack(columns[::-1], axis=1)

    def bounds(self, axes, boxes):
        """Conservative TCP error lower bounds from chords and a linear enclosure."""
        mid = boxes.mean(axis=2)
        h = np.deg2rad(boxes[:, :, 1]-boxes[:, :, 0])*.5
        p, jac = self.evaluate(axes, mid)
        delta = self.goal-p
        radius = norm(jac)
        spans = 2*np.sin(h*.5)*radius
        lower = norm(delta)-spans.sum(axis=1)
        # Moving a joint contributes a quadratic remainder. Previous rotations
        # also rotate its displacement, by at most their summed angular change.
        rest = ((np.cumsum(h, axis=1)-h*.5)*h*radius).sum(axis=1)
        for normal in [delta, *(np.cross(jac[:, a], jac[:, b])
                                 for a, b in combinations(range(axes.shape[1]), 2))]:
            d = np.abs(dot(delta, normal))
            allowance = (np.abs(dot(jac, normal[:, None, :]))*h).sum(axis=1)
            length = norm(normal)
            projected = np.divide(d-allowance, length, out=np.full_like(d, -inf), where=length > 1e-13)
            lower = np.maximum(lower, projected-rest)
        if self.audit is not None:
            rejected = lower > TOLERANCE+PAD
            if rejected.any():
                self.audit.positions(axes[rejected], boxes[rejected])
        return lower, spans

    def cover(self, masks, *, radius=.009, max_boxes=300000):
        """Cover the tolerance ball's preimage. No sampling-based rejection."""
        axes = np.array(masks, dtype=int)
        boxes = self.limits[axes]
        ready = []
        total = excluded = 0
        while len(axes):
            if total+len(axes) > max_boxes:
                return None, total, excluded
            total += len(axes)
            lower, spans = self.bounds(axes, boxes)
            keep = lower <= TOLERANCE+PAD
            if not np.isfinite(lower).all():
                raise ValueError("Nonfinite lower bound")
            excluded += int((~keep).sum())
            ready_now = keep & (spans.sum(axis=1) <= radius)
            for ids, box in zip(axes[ready_now], boxes[ready_now]):
                ready.append((tuple(ids.tolist()), tuple(map(tuple, box.tolist()))))
            active = keep & ~ready_now
            if not active.any():
                break
            axes, boxes = axes[active], boxes[active]
            split = np.argmax(spans[active], axis=1)
            rows = np.arange(len(axes))
            mid = boxes[rows, split].mean(axis=1)
            other = boxes.copy()
            boxes[rows, split, 1] = other[rows, split, 0] = mid
            axes = np.concatenate((axes, axes))
            boxes = np.concatenate((boxes, other))
        return ready, total, excluded


class Orders(BoxSearch):
    """Use the existing swept-edge and whole-box contact tests with variable goals."""

    def __init__(self, arc, axes, repeat=None):
        self.arc, self.arm = arc, arc.arm
        self.start = tuple(map(float, self.arm.degrees))
        self.seq = [[x] for x in self.start]
        if repeat is not None:
            self.seq[repeat].append(len(axes))
        for n, j in enumerate(axes):
            self.seq[j].append(n)
        self.end = tuple(len(s)-1 for s in self.seq)
        self.root = (0,)*len(self.end)
        self.order = self.preferred = None
        self.cache, self.verdicts = {}, {}
        self.stats = dict(transitions=0, blocked=0, two_dimensional=0)


    def edge(self, pose, j, dest, point, box):
        status = super().edge(pose, j, dest, point, box)
        if not status:
            return status
        # A grazing contact may not cover the entire cell. Look for a deeper
        # witness in the intersection of every realization's closed sweep.
        a, b = sorted((interval(pose[j], box), interval(dest, box)))
        lo, hi = a[1], b[0]
        if lo >= hi:
            return status
        q = [at(s, point) for s in pose]
        hit = self.cache[tuple(q), j, at(dest, point)]
        if hit.status not in ("blocked", "contact"):
            return status
        ranges = [(h, box[s]) for h, s in enumerate(pose) if h != j and isinstance(s, int)]
        for s in sorted(range(1, 32), key=lambda i: abs(lo+(hi-lo)*i/32-hit.angle)):
            q[j] = lo+(hi-lo)*s/32
            if obstructed(self.arc, q, ranges):
                self.stats["blocked"] += 1
                return None
        return status

    def probe(self, point, box):
        q = list(self.start)
        ranges = []
        for j, seq in enumerate(self.seq):
            if len(seq) > 1:
                q[j] = point[seq[-1]]
                ranges.append((j, box[seq[-1]]))
        if obstructed(self.arc, q, ranges):
            return "contact", None
        route = self.route(point, box, set(), set())
        if route is None:
            return "blocked", None
        if not route.uncertain:
            return "free", route.path
        return "uncertain", route.uncertain


def candidates(geo, axes, bounds):
    """A clipped local IK probe only. Never use its failure for pruning."""
    mid = bounds.mean(axis=2)
    p, jac = geo.evaluate(axes, mid)
    A = np.swapaxes(jac, 1, 2)
    err = geo.goal-p
    normal = jac @ A + 1e-7*np.eye(axes.shape[1])
    dx = np.linalg.solve(normal, jac @ err[:, :, None])[:, :, 0]
    probe = np.clip(mid+np.rad2deg(dx), bounds[:, :, 0], bounds[:, :, 1])
    d0 = norm(err)
    d1 = norm(geo.evaluate(axes, probe)[0]-geo.goal)
    return np.where((d1 < d0)[:, None], probe, mid), np.minimum(d0, d1)


def inspect_cells(arc, geo, cells, *, max_cells, width, repeat=None):
    """Cover each root by exclusions or return a witness / explicit unresolved count."""
    stats = dict(roots=len(cells), cells=0, splits=0, geometry=0, contact=0, blocked=0, unresolved=0)
    if not cells:
        return None, stats
    queues = {}
    k = len(cells[0][0])
    work = list(cells)
    while work:
        if stats["cells"]+len(work) > max_cells:
            stats["unresolved"] += len(work)
            break
        stats["cells"] += len(work)
        axes = np.asarray([ids for ids, _ in work], dtype=int)
        boxes = np.asarray([b for _, b in work])
        bounds = boxes[:, :k]
        lower, spans = geo.bounds(axes, bounds)
        if not np.isfinite(lower).all():
            raise ValueError("Nonfinite cell bound")
        keep = lower <= TOLERANCE+PAD
        stats["geometry"] += int((~keep).sum())
        if not keep.any():
            break
        probes, errors = candidates(geo, axes[keep], bounds[keep])
        pending = []
        for index, probe, error in zip(np.flatnonzero(keep), probes, errors):
            ids, box = work[index]
            if ids not in queues:
                queues[ids] = Orders(arc, ids, repeat)
            order = queues[ids]
            center = tuple((a+b)*.5 for a, b in box)
            point = tuple(probe.tolist())+center[k:] if error <= TOLERANCE else center
            status, info = order.probe(point, box)
            if status in ("contact", "blocked"):
                if geo.audit is not None:
                    geo.audit.collision(ids, repeat, point, box, status)
                stats[status] += 1
                continue
            if status == "free" and error <= TOLERANCE:
                return info, stats
            available = [i for i, (a, b) in enumerate(box) if b-a > width and a < center[i] < b]
            if not available:
                stats["unresolved"] += 1
                continue
            # Concentrate on coordinates of an undecided sweep. All children
            # still cover the entire parent, including the subdivision plane.
            def score(i):
                w = box[i][1]-box[i][0]
                if status == "uncertain":
                    return (i in info, w)
                return (i < k, spans[index, i] if i < k else w)
            s = max(available, key=score)
            lo, hi = box[s]
            for part in ((lo, center[s]), (center[s], hi)):
                pending.append((ids, box[:s]+(part,)+box[s+1:]))
            stats["splits"] += 1
        work = pending
    if stats["roots"]+stats["splits"] != sum(stats[k] for k in ("geometry", "contact", "blocked", "unresolved")):
        raise AssertionError("Lost endpoint boxes")
    return None, stats


def search(arc, *, max_boxes=300000, max_cells=2500, width=.002, audit=None):
    """Bound the shortest plan in position tasks whose start is outside tolerance."""
    if not (max_boxes > 0 and max_cells > 0 and 0 < width <= 360):
        raise ValueError("Expected positive budget and angular resolution")
    geo = Geometry(arc.arm, audit)
    if norm(geo.goal-geo.tcp) <= TOLERANCE+PAD:
        raise ValueError("Already within the start tolerance or its numerical guard")
    stages = {}
    lower = 1

    def result(path=None):
        return dict(lower=lower, path=path, stages=stages)

    for k in range(1, 4):
        masks = list(combinations(range(len(geo.start)), k))
        cells, total, excluded = geo.cover(masks, radius=.003 if k < 3 else .009, max_boxes=max_boxes)
        stage = stages[str(k)] = dict(masks=len(masks), visited=total, position=excluded)
        if cells is None:
            stage["stop"] = "box_limit"
            return result()
        if 2*excluded+2*len(cells) != total+len(masks):
            raise AssertionError("Incomplete geometric cover")
        path, stats = inspect_cells(arc, geo, cells, max_cells=max_cells, width=width)
        stage.update(stats)
        if path is not None:
            return result(path)
        if k == 1 and stats["unresolved"]:
            return result()
        if k == 2:
            pair_cells = cells
        if k == 3:
            # Three commands can be A,B,A. Revisit the *original* position
            # cells for every pair, even if both direct orders were blocked.
            repeated = stage["repeated"] = []
            for a in sorted({j for pair, _ in pair_cells for j in pair}):
                roots = [(pair, b+(tuple(geo.limits[a].tolist()),)) for pair, b in pair_cells if a in pair]
                path, extra = inspect_cells(arc, geo, roots, repeat=a, max_cells=max_cells, width=width)
                repeated.append(dict(axis=a+1, **extra))
                if path is not None:
                    return result(path)
            if any(r["unresolved"] for r in repeated):
                return result()
        if not stats["unresolved"] and lower == k:
            lower = k+1
    return result()
