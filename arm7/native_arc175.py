"""Conservative single-axis sweeps for the three Phase 17 Menagerie models."""
from math import cos, hypot, isfinite, radians, sin, sqrt

import mujoco as mj
import numpy as np

from .intervals import (ArcChecker, Edge, EPS, BOX, CAPSULE, CYLINDER, PLANE, SPHERE,
                        add, arc_min, cross, dot, sub)
from .witness15 import bands, clamp

MESH = int(mj.mjtGeom.mjGEOM_MESH)


def hull(model, i):
    """Vertices for outer supports and inward halfspaces for contact witnesses.

    MuJoCo 3.17 mesh_graph stores global triangle vertex indices after the
    adjacency data. Check winding and closure before using the inner solid.
    """
    v = model.mesh_vert[model.mesh_vertadr[i]:][:model.mesh_vertnum[i]].astype(float)
    if model.mesh_graphadr[i] < 0:
        raise ValueError("Convex hull graph required")
    graph = model.mesh_graph[model.mesh_graphadr[i]:]
    nv, nf = map(int, graph[:2])
    offset = 2+3*(nv+nf)
    f = graph[offset:offset+3*nf].reshape(-1, 3)
    edges = {(int(x), int(y)) for tri in f for x, y in zip(tri, np.roll(tri, -1))}
    if (nf < 4 or len(edges) != 3*nf or any((y, x) not in edges for x, y in edges)
            or f.min() < 0 or f.max() >= len(v)):
        raise ValueError("Invalid hull topology")
    a, b, c = v[f].transpose(1, 0, 2)
    normals = np.cross(b-a, c-a)
    normals /= np.linalg.norm(normals, axis=1)[:, None]
    offsets = (a*normals).sum(axis=1)
    if not np.all(offsets > EPS):
        raise ValueError("Expected outward faces around the local origin")
    return v, normals, offsets


class NativeArc(ArcChecker):
    """No mesh-to-capsule substitution. Built for one immutable native layout."""

    def __init__(self, arm, resolution=1e-5, max_nodes=4095):
        self.arm = arm
        self.m = m = arm.model
        self.d = mj.MjData(m)
        if (not isfinite(resolution) or resolution < 1e-10 or not isinstance(max_nodes, int)
                or max_nodes < 1 or m.npair or m.opt.disableflags or m.nq != m.njnt
                or np.any(m.jnt_type != mj.mjtJoint.mjJNT_HINGE)
                or np.any(np.ptp(m.jnt_range, axis=1) > 2*np.pi)
                or np.any(m.geom_margin) or np.any(m.geom_gap)
                or np.any(m.geom_contype != 1) or np.any(m.geom_conaffinity != 1)):
            raise ValueError("Unsupported native model or budget")
        self.resolution, self.max_nodes = resolution, max_nodes
        self.nodes = self.queries = self.unknown = 0
        self.points = np.empty(6)
        self.kind = m.geom_type.tolist()
        self.size = m.geom_size.tolist()
        self.floor = m.geom("floor").id
        depth = [-1]*m.nbody
        for b in range(1, m.nbody):
            parent = depth[m.body_parentid[b]]
            depth[b] = parent
            if m.body_jntnum[b]:
                if m.body_jntnum[b] != 1 or m.body_jntadr[b] != parent+1:
                    raise ValueError("Expected serial chain")
                depth[b] += 1
        self.owner = [depth[b] for b in m.geom_bodyid]
        self.mesh = {}
        self.radius = m.geom_rbound.copy()
        for g, kind in enumerate(self.kind):
            if kind == MESH:
                self.mesh[g] = hull(m, m.geom_dataid[g])
                self.radius[g] = np.linalg.norm(self.mesh[g][0], axis=1).max()
            elif kind == PLANE:
                if g != self.floor or m.geom_bodyid[g] != 0:
                    raise ValueError("Expected world floor")
                self.radius[g] = 0.
            elif kind not in (SPHERE, CAPSULE, CYLINDER, BOX) or (kind == BOX and self.owner[g] >= 0):
                raise ValueError("Unsupported native shape")
        # Each pair is oriented downstream first. Only relative rotation matters.
        excluded = set(map(int, m.exclude_signature))
        pairs = []
        for g in range(m.ngeom):
            for h in range(g):
                a, b = sorted((g, h), key=self.owner.__getitem__, reverse=True)
                if self.owner[a] < 0:
                    continue  # Static environment checked at reset.
                u, v = sorted(map(int, m.geom_bodyid[[a, b]]))
                x, y = m.body_weldid[[u, v]]
                if x == y or ((u << 16) | v) in excluded:
                    continue
                if x and y and (m.body_weldid[m.body_parentid[y]] == x or
                                m.body_weldid[m.body_parentid[x]] == y):
                    continue
                pairs.append((a, b))
        self.pairs = np.array(pairs, int)
        self.rotates = [np.array([self.owner[b] < j <= self.owner[a] for a, b in pairs])
                        for j in range(m.nq)]

    def _prepare(self, qpos, joint):
        if (np.shape(qpos) != (self.m.nq,) or not np.isfinite(qpos).all()
                or np.any(np.asarray(qpos) < self.m.jnt_range[:, 0]-1e-12)
                or np.any(np.asarray(qpos) > self.m.jnt_range[:, 1]+1e-12)):
            raise ValueError("Invalid start configuration")
        self.j = joint-1
        self.remaining = self.max_nodes
        self.d.qpos[:] = qpos
        self.d.mocap_pos[:] = self.arm.data.mocap_pos
        self.d.mocap_quat[:] = self.arm.data.mocap_quat
        return None  # Root uses the vectorized pair table.

    def _lower(self, g, normal, c, s, moving):
        """Minimum projection of the full swept solid onto a fixed normal."""
        d = self.d
        center = d.geom_xpos[g].tolist()
        kind = self.kind[g]
        if kind == PLANE:
            return -center[2]  # Called only along negative z.
        rot = d.geom_xmat[g].reshape(3, 3)
        if kind == MESH:
            v = self.mesh[g][0]
            mid = v @ (rot.T @ normal) + dot(center, normal)
            if not moving:
                return float(mid.min())
            # Rodrigues' formula for each vertex, then minimize its sinusoid.
            perp = sub(normal, [dot(self.axis, normal)*k for k in self.axis])
            tangent = cross(normal, self.axis)
            delta = sub(center, self.origin)
            a = v @ (rot.T @ perp) + dot(delta, perp)
            b = v @ (rot.T @ tangent) + dot(delta, tangent)
            amp = np.hypot(a, b)
            return float((mid-a+np.where(-a >= c*amp, -amp, a*c-np.abs(b)*s)).min())
        r, half, _ = self.size[g]
        if kind == BOX:
            return dot(center, normal)-dot(self.size[g], np.abs(rot.T @ normal))
        axis = rot[:, 2].tolist()
        if not moving:
            projection = dot(axis, normal)
            if kind == CYLINDER:
                r *= hypot(*cross(axis, normal))
            return dot(center, normal)-r-half*abs(projection)
        if kind == SPHERE:
            return arc_min(center, self.origin, self.axis, normal, c, s)-r
        if kind == CYLINDER:
            # Upper bound on the projected radius of the rotating end disks.
            least = max(0., *(arc_min(axis, (0., 0., 0.), self.axis, n, c, s)
                               for n in (normal, [-k for k in normal])))
            r *= sqrt(max(0., 1.-least*least))
        return min(arc_min(add(center, t, axis), self.origin, self.axis, normal, c, s)
                   for t in (-half, half))-r

    def _ball(self, g, point):
        """Return a contained ball near a contact, or a negative radius if outside."""
        d = self.d
        center = d.geom_xpos[g].tolist()
        r, half, _ = self.size[g]
        kind = self.kind[g]
        if kind == SPHERE:
            return center, r
        diff = sub(point, center)
        if kind == CAPSULE:
            axis = d.geom_xmat[g, 2::3].tolist()
            return add(center, clamp(dot(diff, axis), half), axis), r
        local = d.geom_xmat[g].reshape(3, 3).T @ diff
        if kind == MESH:
            _, normals, offsets = self.mesh[g]
            radius = float((offsets-normals @ local).min())
        elif kind == CYLINDER:
            radius = min(r-hypot(*local[:2]), half-abs(local[2]))
        elif kind == BOX:
            radius = min(self.size[g]-np.abs(local))
        else:
            raise ValueError("Unsupported inner solid")
        return point, radius

    def _cuts(self, j, x, domain):
        d = self.d
        axis, origin = d.xaxis[j].tolist(), d.xanchor[j].tolist()
        for contact in d.contact:
            a, b = sorted(map(int, contact.geom), key=self.owner.__getitem__, reverse=True)
            last = self.owner[a]
            if last < 0 or contact.dist >= -EPS:
                continue
            if not self.owner[b] < j <= last:
                return [domain], last
            p, r = self._ball(a, contact.pos.tolist())
            if r < 0:
                continue
            tangent = cross(axis, sub(p, origin))
            radial = cross(tangent, axis)
            pivot = add(p, -1., radial)
            if b == self.floor:
                cuts = bands(-radial[2], -tangent[2], pivot[2]-d.geom_xpos[b, 2]-r+EPS, x, domain)
            else:
                other, radius = self._ball(b, contact.pos.tolist())
                if radius < 0 or r+radius <= EPS:
                    continue
                w = sub(other, pivot)
                limit = (dot(w, w)+dot(radial, radial)-(r+radius-EPS)**2)*.5
                cuts = bands(dot(w, radial), dot(w, tangent), limit, x, domain)
            if any(lo <= x <= hi for lo, hi in cuts):
                return cuts, last
        return [], None

    def exclusion(self, q, j, x, domain):
        self.d.qpos[:] = q
        self.arm.check_position(self.d)
        return self._cuts(j, x, domain)

    def _near(self, chord):
        # Reject whole sweeps using enclosing balls and centre displacement.
        pos = self.d.geom_xpos
        a, b = self.pairs.T
        offset = pos-self.origin
        # Compute the perpendicular component directly near the axis.
        perp = offset - (offset @ self.axis)[:, None]*self.axis
        radial = np.sqrt(np.einsum("ij,ij->i", perp, perp))
        moves = self.rotates[self.j]
        bound = self.radius[a]+self.radius[b]+chord*radial[a]*moves+EPS
        diff = pos[a]-pos[b]
        near = np.einsum("ij,ij->i", diff, diff) <= bound*bound
        plane = b == self.floor
        near[plane] = diff[plane, 2] <= bound[plane]
        ids = np.flatnonzero(near)
        return zip(a[ids].tolist(), b[ids].tolist(), moves[ids].tolist())

    def _classify(self, lo, hi, pairs, root, edge):
        mid = (lo+hi)*.5
        half = radians((hi-lo)*.5)
        d = self.d
        d.qpos[self.j] = radians(mid)
        self.arm.check_position(d)
        self.nodes += 1
        self.remaining -= 1
        if d.ncon:
            pair = tuple(self.m.body(self.m.geom_bodyid[g]).name for g in d.contact[0].geom)
            if edge:
                return Edge("contact", mid, pair), []
            cuts, _ = self._cuts(self.j, mid, (lo, hi))
            if any(left <= lo and right >= hi for left, right in cuts):
                return Edge("blocked", mid, pair), []
        self.origin = d.xanchor[self.j].tolist()
        self.axis = d.xaxis[self.j].tolist()
        if root:
            if not np.array_equal(d.geom_xmat[self.floor], np.eye(3).ravel()):
                raise ValueError("Expected horizontal floor")
            pairs = self._near(2*sin(half*.5))
        c, s = cos(half), sin(half)
        pending = []
        for a, b, moves in pairs:
            if b == self.floor:
                normal = (0., 0., 1.)
            else:
                self.queries += 1
                mj.mj_geomDistance(self.m, d, a, b, 10., self.points)
                delta = sub(self.points, self.points[3:])
                norm = hypot(*delta)
                if norm < 1e-14 or not isfinite(norm):
                    pending.append((a, b, moves))
                    continue
                normal = tuple(x/norm for x in delta)
            gap = (self._lower(a, normal, c, s, moves)
                   + self._lower(b, [-x for x in normal], c, s, False))
            if not gap > EPS:  # A nonfinite direction must never certify a sweep.
                pending.append((a, b, moves))
        if not pending and not d.ncon:
            return Edge("free"), []
        return Edge("unknown", mid), pending
