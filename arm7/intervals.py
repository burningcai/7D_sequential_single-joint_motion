"""One-axis swept capsule bounds for the fixed arm7 Scene. Angles in degrees, lengths in m."""
from dataclasses import dataclass
from math import cos, dist, hypot, isfinite, radians, sin

import mujoco as mj
import numpy as np

# A floating-point guard in metres, not a bound on hardware/model error.
EPS = 1e-8
PLANE, SPHERE, CAPSULE, CYLINDER, BOX = (int(t) for t in (
    mj.mjtGeom.mjGEOM_PLANE, mj.mjtGeom.mjGEOM_SPHERE, mj.mjtGeom.mjGEOM_CAPSULE,
    mj.mjtGeom.mjGEOM_CYLINDER, mj.mjtGeom.mjGEOM_BOX))


def dot(a, b):
    return a[0]*b[0] + a[1]*b[1] + a[2]*b[2]


def sub(a, b):
    return a[0]-b[0], a[1]-b[1], a[2]-b[2]


def add(a, t, b):
    return a[0]+t*b[0], a[1]+t*b[1], a[2]+t*b[2]


def cross(a, b):
    x, y, z = a
    u, v, w = b
    return y*w-z*v, z*u-x*w, x*v-y*u


def support(kind, size, axis, n):
    """Maximum projection relative to the centre. Boxes/cylinders are world aligned."""
    if kind == BOX:
        return dot(size, (abs(n[0]), abs(n[1]), abs(n[2])))
    if kind == CYLINDER:
        return size[0]*hypot(n[0], n[1]) + size[1]*abs(n[2])
    if kind == CAPSULE:
        return size[0] + size[1]*abs(dot(axis, n))
    if kind == SPHERE:
        return size[0]
    raise ValueError("Unsupported primitive")


def point_gap(kind, size, axis, v):
    """Distance to a solid, or a negative value inside, for an overlap witness."""
    if kind == PLANE:
        return v[2]
    if kind == BOX:
        return hypot(*(max(0., abs(x)-h) for x, h in zip(v, size)))
    if kind == CYLINDER:
        return hypot(max(0., hypot(*v[:2])-size[0]), max(0., abs(v[2])-size[1]))
    if kind == CAPSULE:
        t = max(-size[1], min(size[1], dot(v, axis)))
        return hypot(*add(v, -t, axis)) - size[0]
    if kind == SPHERE:
        return hypot(*v) - size[0]
    raise ValueError("Unsupported primitive")


def arc_min(p, origin, axis, n, c, s):
    """Minimum projection over a symmetric rotation with cos/sin of its half-width."""
    tangent = cross(axis, sub(p, origin))
    a = dot(cross(tangent, axis), n)
    b = dot(tangent, n)
    amplitude = hypot(a, b)
    # A stationary minimum lies in [-h,h] iff cos(t_min) = -a/amplitude >= cos(h).
    minimum = -amplitude if -a >= c*amplitude else a*c-abs(b)*s
    return dot(p, n)-a+minimum


@dataclass(frozen=True)
class Interval:
    lo: float
    hi: float
    status: str


@dataclass(frozen=True)
class Edge:
    status: str
    angle: float | None = None
    pair: tuple[str, str] | None = None

    @property
    def free(self):
        return self.status == "free"


def reachable(intervals, current):
    """Only the free component containing current is traversable in one command."""
    return next((x for x in intervals if x.status == "free" and x.lo <= current <= x.hi), None)


class ArcChecker:
    """Conservative subdivision for a serial chain of capsules in arm7.scene.Scene.

    Only a separating projection may certify free space. MuJoCo closest points
    suggest directions but its reported distance is never used as a lower bound.
    """
    def __init__(self, scene, resolution=.005, margin=0., max_nodes=4095):
        if not (isfinite(resolution) and resolution >= 1e-10 and isfinite(margin) and margin >= 0
                and isinstance(max_nodes, int) and max_nodes >= 1):
            raise ValueError("Invalid resolution, margin or subdivision budget")
        self.scene = scene
        self.arm = scene.arm
        self.m = m = self.arm.model
        self.d = mj.MjData(m)
        self.resolution, self.margin, self.max_nodes = resolution, margin, max_nodes
        self.nodes = self.queries = self.unknown = 0
        self.floor = m.geom("floor").id
        self.links = tuple(scene.links)
        self.kind = m.geom_type.tolist()
        bodies = m.geom_bodyid[scene.links]
        if (not m.nq or m.nq != m.njnt or m.npair or m.nexclude or np.any(m.geom_margin)
                or np.any(np.ptp(m.jnt_range, axis=1) > 2*np.pi)
                or m.opt.disableflags or np.any(m.geom_contype != m.geom_conaffinity)
                or np.any(m.jnt_type != mj.mjtJoint.mjJNT_HINGE)
                or list(m.jnt_bodyid) != list(bodies)
                or list(m.body_parentid[bodies]) != [0, *bodies[:-1]]
                or any(self.kind[i] != CAPSULE for i in self.links)
                or self.kind[self.floor] != PLANE):
            raise ValueError("Expected unmodified arm7 collision model")
        static = [i for i in range(m.ngeom) if m.geom_contype[i]
                  and i not in self.links and i != self.floor]
        if any(m.body_mocapid[m.geom_bodyid[i]] < 0 or
               self.kind[i] not in (SPHERE, BOX, CYLINDER) for i in static):
            raise ValueError("Unexpected collidable geometry")
        self.static = static
        self.pair_cache = {}
        self.points = np.empty(6)

    def _prepare(self, qpos, joint):
        if (np.shape(qpos) != (self.m.nq,) or not np.isfinite(qpos).all()
                or np.any(np.asarray(qpos) < self.m.jnt_range[:, 0]-1e-12)
                or np.any(np.asarray(qpos) > self.m.jnt_range[:, 1]+1e-12)):
            raise ValueError("Invalid start configuration")
        if not self.scene.active:
            raise ValueError("Place a scene before checking an arc")
        self.d.qpos[:] = qpos
        self.d.mocap_pos[:] = self.arm.data.mocap_pos
        self.d.mocap_quat[:] = self.arm.data.mocap_quat
        self.j = joint-1
        self.remaining = self.max_nodes
        self.size = self.m.geom_size.tolist()  # Resized on every Scene.place.
        obstacles = [self.floor, *self.scene.active]
        if any(b not in self.static for b in self.scene.active):
            raise ValueError("Unsupported scene geometry")
        self.bounds = {}
        for b in obstacles[1:] + list(self.links):
            r, h, w = self.size[b]
            self.bounds[b] = r+h if self.kind[b] == CAPSULE else hypot(r, h, w)
        # Pairs on the same side of the hinge have invariant relative pose.
        key = (self.j, tuple(obstacles))
        if key not in self.pair_cache:
            pairs = []
            for i, a in enumerate(self.links):
                pairs.extend((a, b, i >= self.j) for b in obstacles)
                # MuJoCo filters parent-child pairs. Earlier links are upstream.
                for k in range(i-1):
                    pairs.append((a, self.links[k], k < self.j <= i))
            self.pair_cache[key] = pairs
        return self.pair_cache[key]

    def _classify(self, lo, hi, pairs, root, edge):
        mid = (lo+hi)*.5
        half = radians((hi-lo)*.5)
        c, s, chord = cos(half), sin(half), 2*sin(half*.5)
        m, d = self.m, self.d
        d.qpos[self.j] = radians(mid)
        self.arm.check_position(d)
        self.nodes += 1
        self.remaining -= 1
        if root:
            # Scene.place parks all unused primitives at z=-3 or below.
            if any(d.geom_xpos[b, 2] > -2. for b in self.static if b not in self.scene.active):
                raise ValueError("Unexpected active obstacle outside Scene.place")
            for b in [self.floor, *self.scene.active]:
                if not np.array_equal(d.geom_xmat[b], np.eye(3).ravel()):
                    raise ValueError("Expected world-aligned obstacles and floor")
        if edge and d.ncon:
            a, b = d.contact[0].geom
            return Edge("contact", mid, (m.geom(a).name, m.geom(b).name)), []
        origin, axis = d.xanchor[self.j].tolist(), d.xaxis[self.j].tolist()
        pos = d.geom_xpos.tolist()
        axes = d.geom_xmat[:, 2::3].tolist()
        pending = []
        last = None
        for a, b, moves in pairs:
            center, other = pos[a], pos[b]
            kind = self.kind[b]
            if a != last:
                last = a
                radius, length, _ = self.size[a]
                tips = (add(center, -length, axes[a]), add(center, length, axes[a]))
                travel = chord*hypot(*cross(axis, sub(center, origin)))
            if kind != PLANE and dist(center, other) > (
                    self.bounds[a]+self.bounds[b]+(travel if moves else 0.)+self.margin+EPS):
                continue
            if kind == PLANE:
                normal = (0., 0., 1.)
                offset = other[2]
                witness = min(tips, key=lambda p: p[2])
            else:
                self.queries += 1
                mj.mj_geomDistance(m, d, a, b, 10., self.points)
                p = self.points.tolist()
                delta = sub(p, p[3:])
                if dot(delta, sub(center, other)) < 0:
                    delta = sub(p[3:], p)
                norm = hypot(*delta)
                if norm <= 1e-14 or not isfinite(norm):
                    pending.append((a, b, moves))
                    continue
                normal = tuple(x/norm for x in delta)
                offset = dot(other, normal) + support(kind, self.size[b], axes[b], normal)
                t = max(-length, min(length, dot(sub(p, center), axes[a])))
                witness = add(center, t, axes[a])
            threshold = offset+radius+self.margin+EPS
            if moves:
                separated = all(arc_min(tip, origin, axis, normal, c, s) > threshold for tip in tips)
            else:
                separated = all(dot(tip, normal) > threshold for tip in tips)
            if separated:
                continue
            # A particular point on the centreline stays inside the inflated
            # obstacle for the entire arc if its maximum travel fits the overlap.
            gap = point_gap(kind, self.size[b], axes[b], sub(witness, other))
            move = chord*hypot(*cross(axis, sub(witness, origin))) if moves else 0.
            if gap+move < radius+self.margin-EPS:
                return Edge("blocked", mid, (m.geom(a).name, m.geom(b).name)), []
            pending.append((a, b, moves))
        if not pending and not d.ncon:
            return Edge("free"), []
        return Edge("unknown", mid), pending

    def _walk(self, lo, hi, pairs, root, edge):
        if self.remaining <= 0:
            yield lo, hi, Edge("unknown")
            return
        result, pending = self._classify(lo, hi, pairs, root, edge)
        if (result.status != "unknown" or hi-lo <= self.resolution
                or not pending or not any(p[2] for p in pending)):
            yield lo, hi, result
            return
        mid = (lo+hi)*.5
        if mid == lo or mid == hi:
            yield lo, hi, result
            return
        yield from self._walk(lo, mid, pending, False, edge)
        yield from self._walk(mid, hi, pending, False, edge)

    def check(self, qpos, joint, target):
        """qpos is in radians, target in absolute degrees. Reject unresolved arcs."""
        self.arm._validate(joint, target)
        pairs = self._prepare(qpos, joint)
        lo, hi = sorted((float(np.rad2deg(qpos[joint-1])), float(target)))
        uncertain = None
        for _, _, result in self._walk(lo, hi, pairs, True, True):
            if result.status in ("contact", "blocked"):
                return result
            if not result.free:
                uncertain = result
        if uncertain:
            self.unknown += 1
            return uncertain
        return Edge("free")

    def can_execute_from(self, qpos, joint, target):
        return self.check(qpos, joint, target).free

    def intervals(self, qpos, joint):
        """Label the entire joint range, coalescing contiguous cells of the same kind."""
        self.arm._validate_joint(joint)
        pairs = self._prepare(qpos, joint)
        lo, hi = self.arm.limits[joint-1].tolist()
        out = []
        for left, right, result in self._walk(lo, hi, pairs, True, False):
            if out and out[-1].status == result.status:
                left = out.pop().lo
            out.append(Interval(left, right, result.status))
        return out
