"""Geometry used only on the checking side of the Phase 18.27 audit."""
from collections import Counter
from itertools import combinations
from math import radians, sin

import mujoco as mj
import numpy as np

G = mj.mjtGeom
NORM = np.linalg.norm


def require(test, reason):
    if not test:
        raise ValueError(reason)


def mesh(m, i):
    """A closed oriented triangle chain around zero, using the compiled hull.

    Its triangles lie in the convex hull. A ball on the origin side of every
    triangle plane is in that hull (nonzero winding is constant inside).
    """
    v = m.mesh_vert[m.mesh_vertadr[i]:][:m.mesh_vertnum[i]].astype(float)
    start = int(m.mesh_graphadr[i])
    require(start >= 0, "Missing hull")
    nv, nf = map(int, m.mesh_graph[start:start+2])
    start += 2+3*nv+3*nf
    tri = m.mesh_graph[start:start+3*nf].reshape(nf, 3)
    require(nf >= 4 and tri.min() >= 0 and tri.max() < len(v), "Bad mesh index")
    edges = Counter((row[k-1], row[k]) for row in tri for k in range(3))
    require(all(n == edges[b, a] == 1 for (a, b), n in edges.items()), "Open hull")
    # Solve n . v = 1 on each triangular face instead of importing face normals.
    faces = v[tri]
    require(np.all(np.linalg.det(faces) > 0), "Invalid orientation")
    planes = np.linalg.solve(faces, np.ones((nf, 3, 1)))[:, :, 0]
    lengths = NORM(planes, axis=1)
    require(np.max(np.abs(faces @ planes[:, :, None]-1)) < 1e-9, "Unstable plane")
    return v, planes, lengths


def ancestors(m, body):
    joints = set()
    while body:
        if m.body_jntnum[body]:
            require(m.body_jntnum[body] == 1, "Nonserial model")
            joints.add(int(m.body_jntadr[body]))
        body = m.body_parentid[body]
    require(joints == set(range(len(joints))), "Unexpected joint order")
    return joints


class Solids:
    def __init__(self, m, guard):
        self.guard = guard
        self.m, self.d = m, mj.MjData(m)
        require(m.nq == m.njnt and np.all(m.jnt_type == mj.mjtJoint.mjJNT_HINGE)
                and np.all(np.ptp(m.jnt_range, axis=1) <= 2*np.pi)
                and not (m.npair or m.opt.disableflags or m.geom_margin.any() or m.geom_gap.any())
                and np.all(m.geom_contype == 1) and np.all(m.geom_conaffinity == 1),
                "Unsupported collision settings")
        self.links = [ancestors(m, b) for b in m.geom_bodyid]
        require(len(ancestors(m, m.site("tcp").bodyid[0])) == m.nq, "Wrong end effector")
        self.hulls = {g: mesh(m, m.geom_dataid[g]) for g in range(m.ngeom)
                      if m.geom_type[g] == G.mjGEOM_MESH}
        self.pairs = {}
        for a, b in combinations(range(m.ngeom), 2):
            if len(self.links[a]) < len(self.links[b]):
                a, b = b, a
            if not self.links[a]:
                continue
            x, y = sorted(map(int, m.geom_bodyid[[a, b]]))
            u, v = m.body_weldid[[x, y]]
            if u == v or (65536*x+y) in m.exclude_signature:
                continue
            if u and v and (u == m.body_weldid[m.body_parentid[v]]
                           or v == m.body_weldid[m.body_parentid[u]]):
                continue
            self.pairs[a, b] = sorted(self.links[a]-self.links[b])
        self.extent = m.geom_rbound.copy()
        for g, (vertices, _, _) in self.hulls.items():
            self.extent[g] = NORM(vertices, axis=1).max()

    def place(self, degrees):
        self.d.qpos[:] = np.deg2rad(degrees)
        mj.mj_fwdPosition(self.m, self.d)

    def inside(self, g, point):
        m, d = self.m, self.d
        kind = m.geom_type[g]
        p, rot = d.geom_xpos[g], d.geom_xmat[g].reshape(3, 3)
        z = rot.T @ (point-p)
        r, h, _ = m.geom_size[g]
        if kind == G.mjGEOM_SPHERE:
            return p, r
        if kind == G.mjGEOM_CAPSULE:
            return p+rot[:, 2]*np.clip(z[2], -h, h), r
        if g in self.hulls:
            _, planes, lengths = self.hulls[g]
            return point, np.min((1-planes @ z)/lengths)
        if kind == G.mjGEOM_CYLINDER:
            return point, min(r-NORM(z[:2]), h-abs(z[2]))
        require(kind == G.mjGEOM_BOX, "Unknown solid")
        return point, np.min(m.geom_size[g]-abs(z))

    def penetration(self, bounds, a, b, point):
        require(type(a) is type(b) is int and (a, b) in self.pairs, "Disabled pair")
        require(isinstance(point, list) and len(point) == 3
                and all(type(x) in (int, float) for x in point)
                and np.isfinite(point).all(), "Invalid point")
        self.place(np.mean(bounds, axis=1))
        d = self.d
        p, r = self.inside(a, point)
        margin = r
        if self.m.geom_type[b] == G.mjGEOM_PLANE:
            overlap = r+d.geom_xpos[b, 2]-p[2]
        else:
            q, s = self.inside(b, point)
            margin = min(r, s)
            overlap = r+s-NORM(np.subtract(p, q))
        for j in self.pairs[a, b]:
            lo, hi = bounds[j]
            radius = NORM(np.cross(np.subtract(p, d.xanchor[j]), d.xaxis[j]))
            overlap -= 2*radius*sin(radians(hi-lo)/4)
        require(np.isfinite([overlap, margin]).all() and min(overlap, margin) > self.guard,
                "Inadequate obstruction")
        return float(min(overlap, margin))

    def support(self, g, direction):
        m, d = self.m, self.d
        kind = m.geom_type[g]
        v = direction @ d.geom_xmat[g].reshape(3, 3)
        r, h, _ = m.geom_size[g]
        if g in self.hulls:
            return np.max(self.hulls[g][0] @ v)
        if kind == G.mjGEOM_BOX:
            return abs(v) @ m.geom_size[g]
        if kind == G.mjGEOM_CYLINDER:
            return r*NORM(v[:2])+h*abs(v[2])
        require(kind in (G.mjGEOM_CAPSULE, G.mjGEOM_SPHERE), "Unknown support")
        return r+(h*abs(v[2]) if kind == G.mjGEOM_CAPSULE else 0.)

    def gap(self, a, b):
        # The distance oracle only proposes a normal. Verify the projection
        # of both full shapes even if the proposed closest points are wrong.
        m, d = self.m, self.d
        delta = d.geom_xpos[b]-d.geom_xpos[a]
        if m.geom_type[b] == G.mjGEOM_PLANE:
            return -delta[2]-self.support(a, np.array([0., 0., -1.]))
        coarse = NORM(delta)-self.extent[a]-self.extent[b]
        if coarse > .02:
            return coarse
        points = np.zeros(6)
        mj.mj_geomDistance(m, d, a, b, 10., points)
        normal = points[3:]-points[:3]
        length = NORM(normal)
        if length <= 1e-14:
            return coarse
        normal /= length
        return max(coarse, normal @ delta-self.support(a, normal)-self.support(b, -normal))

    def sweep(self, q, j, target):
        moving = [pair for pair, axes in self.pairs.items() if j in axes]
        pending = [(q[j], target, 0)]
        slack = []
        while pending:
            lo, hi, depth = pending.pop()
            mid = (lo+hi)*.5
            pose = q.copy()
            pose[j] = mid
            self.place(pose)
            require(not self.d.ncon, "Contact on upper path")
            chord = 2*sin(radians(abs(hi-lo))/4)
            residual = []
            for a, b in moving:
                # Entire shape is inside the bounding sphere. Distance to
                # the anchor bounds distance to the axis.
                radius = NORM(self.d.geom_xpos[a]-self.d.xanchor[j])+self.extent[a]
                residual.append(self.gap(a, b)-radius*chord)
            if np.all(np.array(residual) > self.guard):
                slack.append(float(min(residual)))
            else:
                require(depth < 28, "Unresolved upper path")
                pending.extend([(lo, mid, depth+1), (mid, hi, depth+1)])
        return slack
