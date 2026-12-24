"""Approximate first obstacle intersection of a single-joint rotation."""
import numpy as np

HORIZON_DEG = 75.
ARC_DIM = 14


def proxies(objects):
    """Fit spheres to the scene once per reset. Box corners and caps are approximate."""
    centers, radii = [], []
    for obj in objects:
        center = np.asarray(obj["center"])
        size = np.asarray(obj["size"])
        if obj["kind"] == "sphere":
            offsets = np.zeros((1, 3))
            radius = size[0]
        elif obj["kind"] == "cylinder":
            r, half = size
            n = max(2, min(8, int(np.ceil(2 * half / max(r, .01)))))
            offsets = np.zeros((n, 3))
            offsets[:, 2] = np.linspace(-half, half, n) * (1 - 1/n)
            radius = np.hypot(r, .8 * half / n)
        else:
            offsets = np.array([[x, y, z] for x in (-.5, .5) for y in (-.5, .5)
                                for z in (-2/3, 0., 2/3)]) * size
            radius = .85 * np.linalg.norm(size / [2, 2, 3])
        centers.extend(center + offsets)
        radii.extend([radius] * len(offsets))
    return np.array(centers), np.array(radii)


class ArcFeatures:
    """Point samples on each capsule rotate on circles about upstream hinge axes."""
    def __init__(self, scene):
        self.scene = scene
        size = scene.arm.model.geom_size[scene.links]
        # At most 4 cm between samples. Inflate slightly between centreline samples.
        counts = np.ceil(size[:, 1] / .02).astype(int) + 1
        links = np.repeat(np.arange(7), counts)
        self.geoms = np.array(scene.links)[links]
        self.offset = np.concatenate([np.linspace(-h, h, n) for h, n in zip(size[:, 1], counts)])
        self.radii = np.hypot(size[links, 0], .75 * size[links, 1] / (counts[links] - 1))
        self.joint, self.point = np.nonzero(np.arange(7)[:, None] <= links)
        self.ends = np.flatnonzero(np.diff(self.joint, prepend=-1))

    def reset(self):
        self.centers, radii = proxies(self.scene.objects)
        self.threshold = (self.radii[:, None] + radii + .003) ** 2

    def observe(self):
        d = self.scene.arm.data
        points = d.geom_xpos[self.geoms] + self.offset[:, None] * d.geom_xmat[self.geoms, 2::3]
        diff = self.centers[None] - points[:, None]
        c = np.einsum("ijk,ijk->ij", diff, diff) - self.threshold
        # Allow departure if the fitted spheres already overlap.
        c = np.maximum(c[self.point], 1e-8)
        axes = d.xaxis[self.joint]
        arm = points[self.point] - d.xanchor[self.joint]
        tangent = np.cross(axes, arm)
        radial = arm - axes * np.einsum("ij,ij->i", axes, arm)[:, None]
        rel = diff[self.point]
        # Squared separation minus radii squared is c + 2a(1-cos t) - 2b sin t.
        # Substitute u=tan(t/2) and use the reciprocal of the earliest positive root.
        a = np.einsum("ij,ikj->ik", radial, rel) + (radial * radial).sum(1, keepdims=True)
        b = 2 * np.einsum("ij,ikj->ik", tangent, rel)
        disc = b*b - c*(c + 4*a)
        root = np.sqrt(np.maximum(disc, 0.))
        inv = np.where(disc >= 0., 1. / c, 0.)
        rates = np.concatenate([np.maximum.reduceat(((root + sign*b)*inv).max(1), self.ends)
                                for sign in (1., -1.)])
        angle = np.degrees(2 * np.arctan2(1., rates))
        return np.minimum(angle, HORIZON_DEG)
