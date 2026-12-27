"""Sufficient collision intervals from balls contained in the contacting solids."""
from math import acos, atan2, degrees, hypot

import mujoco as mj

from .intervals import BOX, CAPSULE, CYLINDER, PLANE, SPHERE, EPS, add, cross, dot, sub


def bands(a, b, threshold, x, domain):
    """Closed subsets of a*cos(t-x)+b*sin(t-x) >= threshold; public angles in degrees."""
    r = hypot(a, b)
    if threshold <= -r:
        return [domain]
    if threshold >= r:
        return []
    peak = x + degrees(atan2(b, a))
    width = degrees(acos(threshold/r))
    lo, hi = domain
    return [(max(lo, t-width), min(hi, t+width)) for n in range(-2, 3)
            if lo <= (t := peak+360*n)+width and t-width <= hi]


def clamp(x, limit):
    return min(limit, max(-limit, x))


def balls(kind, size, axis, center, point):
    """Each ball is contained in the fixed solid, including zero-radius points."""
    v = sub(point, center)
    if kind == SPHERE:
        yield center, size[0]
    elif kind == CAPSULE:
        yield add(center, clamp(dot(v, axis), size[1]), axis), size[0]
    elif kind == BOX:
        for r in (0., min(size)*.25, min(size)):
            yield tuple(c+clamp(t, h-r) for c, t, h in zip(center, v, size)), r
    elif kind == CYLINDER:
        for r in (0., min(size[:2])*.25, min(size[:2])):
            scale = min(1., (size[0]-r)/max(hypot(*v[:2]), 1e-15))
            yield add(center, 1., (v[0]*scale, v[1]*scale, clamp(v[2], size[1]-r))), r


def exclusion(arc, q, j, x, domain):
    """At this fixed pose except for joint j, return blocked bands and last dependent link.

    j and the returned link index are zero-based. Only downstream bits of the
    subset mask may be ignored. Recompute contacts on a private data object.
    """
    if hasattr(arc, "exclusion"):
        return arc.exclusion(q, j, x, domain)
    m, d = arc.m, arc.d
    d.qpos[:] = q
    arc.arm.check_position(d)
    if not d.ncon:
        return [], None
    origin, axis = d.xanchor[j].tolist(), d.xaxis[j].tolist()
    for contact in d.contact:
        a, b = map(int, contact.geom)
        if b in arc.links and (a not in arc.links or a < b):
            a, b = b, a
        if a not in arc.links:
            continue
        i = arc.links.index(a)
        fixed = arc.links.index(b) if b in arc.links else -1
        if contact.dist >= -EPS:
            continue
        if j > i or j <= fixed:
            return [domain], i
        center = d.geom_xpos[a].tolist()
        direction = d.geom_xmat[a, 2::3].tolist()
        r, half, _ = arc.size[a]
        t = clamp(dot(sub(contact.pos, center), direction), half)
        p = add(center, t, direction)
        tangent = cross(axis, sub(p, origin))
        radial = cross(tangent, axis)
        pivot = add(p, -1., radial)
        other = d.geom_xpos[b].tolist()
        kind = arc.kind[b]
        if kind == PLANE:
            cuts = bands(-radial[2], -tangent[2], pivot[2]-other[2]-r+EPS, x, domain)
        else:
            cuts = []
            for ball, radius in balls(kind, arc.size[b], d.geom_xmat[b, 2::3], other, p):
                w = sub(ball, pivot)
                limit = (dot(w, w)+dot(radial, radial)-(r+radius-EPS)**2)*.5
                cuts.extend(bands(dot(w, radial), dot(w, tangent), limit, x, domain))
        if any(lo < x < hi for lo, hi in cuts):
            return cuts, i
    return [], None
