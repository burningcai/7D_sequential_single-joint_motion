"""Variable-size obstacle sets for the sequential arm. All dimensions in metres."""
from xml.etree import ElementTree as ET

import mujoco as mj
import numpy as np

from .controller import Arm, Collision, MODEL

SLOTS = 4
KINDS = ("sphere", "box", "cylinder")
# MuJoCo sizes: radius, box half-extents, or (radius, half-height).
MAX_SIZE = {"sphere": (.12,), "box": (.12, .12, .16), "cylinder": (.12, .16)}
COLORS = (".96 .23 .14 .9", ".96 .51 .09 .9", ".59 .32 .9 .9")
OBS_DIM = 13 + SLOTS * 10
GAP_LIMIT = .35
LINK_OBS_DIM = OBS_DIM + SLOTS * 7 + 14


def make_arm(*, tree=None, home=None):
    if tree is None:
        tree = ET.parse(MODEL)
    world = tree.find("worldbody")
    # Compile conservative bounds once per worker. Only shrink primitives at reset.
    # Inactive mocap bodies (including the original ball) stay below the floor.
    for i in range(SLOTS):
        for shape, color in zip(KINDS, COLORS):
            name = f"object_{i}_{shape}"
            body = ET.SubElement(world, "body", name=name, mocap="true", pos="0 0 -4")
            ET.SubElement(body, "geom", name=name, type=shape, rgba=color,
                          size=" ".join(map(str, MAX_SIZE[shape])))
    xml = ET.tostring(tree.getroot(), encoding="unicode")
    return Arm(model=mj.MjModel.from_xml_string(xml), home=home)


def random_obstacles(rng, count, start, goal, single_sphere=False):
    obstacles, bounds = [], []
    for slot in range(count):
        for _ in range(50):
            kind = "sphere" if single_sphere else str(rng.choice(KINDS))
            if kind == "sphere":
                size = rng.uniform(.045, .095, 1)
                radius, height = size[0], size[0]
            elif kind == "box":
                size = rng.uniform([.035, .035, .045], [.07, .07, .105])
                radius, height = np.linalg.norm(size), size[2]
            else:
                size = rng.uniform([.04, .05], [.075, .115])
                radius, height = np.linalg.norm(size), size[1]
            center = start + rng.uniform(.25, .75) * (goal - start)
            center += rng.normal(0, .085 if slot == 0 else .16, 3)
            if center[2] < height + .01 or np.linalg.norm(center) > 1.15:
                continue
            if any(np.linalg.norm(center - p) < radius + r for p, r in bounds):
                continue
            if min(np.linalg.norm(center - p) for p in (start, goal)) < radius + .045:
                continue
            bounds.append((center, radius))
            obstacles.append(dict(kind=kind, center=center.tolist(), size=size.tolist()))
            break
        else:
            return None
    return obstacles


class Scene:
    def __init__(self, arm):
        self.arm = arm
        self.level = 3
        self.tokens = np.zeros((SLOTS, 10), np.float32)
        self.active = []
        self.objects = []
        self.links = [arm.model.geom(f"g{i}").id for i in range(1, arm.model.nq+1)]

    def link_features(self):
        """Capped surface distances and signed local approach rates, without rollouts."""
        m, d = self.arm.model, self.arm.data
        gaps = np.full((SLOTS, 7), GAP_LIMIT)
        rates = np.zeros((2, 7))
        points, jac = np.empty(6), np.empty((3, 7))
        for slot, obstacle in enumerate(self.active):
            for i, geom in enumerate(self.links):
                gap = mj.mj_geomDistance(m, d, geom, obstacle, GAP_LIMIT, points)
                if gap >= GAP_LIMIT:
                    continue
                gaps[slot, i] = max(0., gap)
                if gap <= 1e-9:
                    continue
                # Normal points from the moving link toward the fixed obstacle.
                mj.mj_jac(m, d, jac, None, points[:3], m.geom_bodyid[geom])
                closing = (points[3:] - points[:3]) @ jac / gap
                # Smoothly fade distant pairs and regularize near contact (5 mm).
                closing *= (GAP_LIMIT - gap) / (gap + .005)
                np.maximum(rates[0], closing, out=rates[0])
                np.maximum(rates[1], -closing, out=rates[1])
        return np.concatenate((gaps.ravel(), np.log1p(rates.ravel())))

    def place(self, angles, goal, objects):
        if not 1 <= len(objects) <= SLOTS:
            raise ValueError("Supply 1 to 4 obstacles")
        arm = self.arm
        arm.reset(angles, goal)
        self.tokens.fill(0)
        self.active = []
        for slot, obj in enumerate(objects):
            shape = obj["kind"]
            pos, size = np.asarray(obj["center"], float), np.asarray(obj["size"], float)
            if shape not in KINDS or pos.shape != (3,) or not np.isfinite(pos).all():
                raise ValueError("Invalid obstacle type or xyz")
            if (size.shape != (len(MAX_SIZE[shape]),) or not np.isfinite(size).all()
                    or (size <= 0).any() or (size > MAX_SIZE[shape]).any()
                    or pos[2] < size[-1]):
                raise ValueError(f"Invalid {shape} size or below floor")
            geom = arm.model.geom(f"object_{slot}_{shape}")
            geom.size[:len(size)] = size
            body = arm.model.geom_bodyid[geom.id]
            arm.data.mocap_pos[arm.model.body_mocapid[body]] = pos
            self.active.append(geom.id)
            half = size if shape == "box" else [size[0], size[0], size[-1]]
            self.tokens[slot, :6] = [*pos, *half]
            self.tokens[slot, 6 + KINDS.index(shape)] = 1.
            self.tokens[slot, 9] = 1.
        mj.mj_forward(arm.model, arm.data)
        if arm.data.ncon:
            raise Collision("Robot overlaps a scene obstacle")
        self.objects = objects
        self.initial = np.asarray(angles, float).tolist()

    def sample(self, rng, home, *, with_rotation=False):
        # Draw count once to avoid bias toward easy, sparsely populated scenes.
        level = self.level
        count = int(rng.integers(1, level + 1)) if level < 4 else 4
        spread = np.array([25., 15., 23., 22., 25., 20., 25.])
        for _ in range(300):
            start_q = home + rng.uniform(-1, 1, 7) * spread * (0., .45, 1., 1.)[level-1]
            goal_q = home + rng.uniform(-1, 1, 7) * [65, 32, 45, 50, 45, 42, 50]
            try:
                self.arm.reset(start_q)
                start = self.arm.tcp
                self.arm.reset(goal_q)
                goal = self.arm.tcp
                if min(start[2], goal[2]) < .12 or np.linalg.norm(goal - start) < .32:
                    continue
                objects = random_obstacles(rng, count, start, goal, level == 1)
                if objects is None:
                    continue
                self.place(goal_q, goal, objects)
                if with_rotation:
                    rotation = self.arm.data.site_xmat[self.arm.model.site("tcp").id].copy()
                self.place(start_q, goal, objects)
                return rotation if with_rotation else None
            except Collision:
                continue
        raise RuntimeError("Could not sample a valid multi-obstacle scene")
