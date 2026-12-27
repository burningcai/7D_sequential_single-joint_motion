"""Single-coordinate baselines. Configuration-space arguments here are in degrees."""
import heapq
from time import perf_counter

import mujoco as mj
import numpy as np

from .ik import IKSolver, TOLERANCE


class Exhausted(Exception):
    pass


class Budget:
    def __init__(self, checks=None, ms=None):
        self.limit = checks
        self.ms = ms
        self.checks = self.nodes = self.attempts = self.endpoints = 0
        self.start = perf_counter()

    @property
    def elapsed(self):
        return (perf_counter()-self.start)*1000

    def tick(self):
        if self.ms is not None and self.elapsed >= self.ms:
            raise Exhausted("time")

    def check(self):
        self.tick()
        if self.limit is not None and self.checks >= self.limit:
            raise Exhausted("checks")
        self.checks += 1

    def expand(self):
        self.tick()
        self.nodes += 1


def astar(arm, target):
    """Lexicographic Manhattan A* on a finite lattice augmented with both endpoints."""
    start, goal = tuple(arm.degrees), tuple(target)
    grid = [sorted({s, t, *np.arange(lo, hi, 30.)}) for s, t, (lo, hi)
            in zip(start, goal, arm.limits)]
    # Lazy edge validation: expensive samples are spent only on popped edges.
    queue = [(0, 0., start, 0, 0., [], start)]
    costs = {}
    while queue:
        _, _, q, n, travel, path, parent = heapq.heappop(queue)
        if q in costs and costs[q] <= (n, travel):
            continue
        if path and not arm.can_execute_from(np.deg2rad(parent), *path[-1]):
            continue
        costs[q] = (n, travel)
        if q == goal:
            return path
        arm.meter.expand()
        for j, angles in enumerate(grid):
            # A single command can jump to any lattice angle, not through contact.
            for angle in sorted(angles, key=lambda x: abs(x-goal[j])):
                if q[j] == angle:
                    continue
                child = q[:j]+(angle,)+q[j+1:]
                g = (n+1, travel+abs(q[j]-angle))
                if child in costs and costs[child] <= g:
                    continue
                steps = n+1+sum(x != y for x, y in zip(child, goal))
                if steps > 32:
                    continue
                length = g[1]+sum(abs(x-y) for x, y in zip(child, goal))
                heapq.heappush(queue, (steps, length, child, *g, path+[(j+1, float(angle))], q))
    return None


def connect(arm, target, rng, iterations=512, *, edge_check=None, random_start=False):
    """Bidirectional RRT-Connect. Extend only along the largest remaining coordinate."""
    start = arm.degrees
    trees = [[(start, [])], [(target, [])]]

    def extend(tree, toward, greedy):
        q, path = min(tree, key=lambda node: np.abs(node[0]-toward).sum())
        while len(path) < 32:
            arm.meter.expand()
            delta = toward-q
            if np.max(np.abs(delta)) < 1e-10:
                return q, path
            moved = False
            for j in np.argsort(-np.abs(delta)):
                if abs(delta[j]) < 1e-10:
                    break
                q1 = q.copy()
                q1[j] = toward[j] if abs(delta[j]) <= 30 else q[j]+30*np.sign(delta[j])
                if (edge_check or arm.can_execute_from)(np.deg2rad(q), int(j)+1, q1[j]):
                    path = path+[(int(j)+1, float(q1[j]), float(q[j]))]
                    q = q1
                    tree.append((q, path))
                    moved = True
                    break
            if not moved:
                return None
            if not greedy or np.max(np.abs(toward-q)) < 1e-10:
                return q, path
        return None

    lo, hi = arm.limits.T
    for i in range(iterations):
        side = i % 2
        other = trees[1-side]
        goal_bias = i % 5 == 0 and (i != 0 or not random_start)
        sample = other[0][0] if goal_bias else rng.uniform(lo, hi)
        node = extend(trees[side], sample, False)
        if node is None:
            continue
        joined = extend(other, node[0], True)
        if joined is None:
            continue
        left, right = (joined, node) if side else (node, joined)
        if len(left[1])+len(right[1]) <= 32:
            return ([(j, end) for j, end, _ in left[1]] +
                    [(j, prev) for j, _, prev in reversed(right[1])])
    return None


OFFSETS = (15, -15, 35, -35, 60, -60)


def detour(ik, target):
    """Development probe only. One temporary first command at a fixed IK endpoint."""
    arm = ik.arm
    q = arm.data.qpos.copy()
    angles = arm.degrees
    try:
        for delta in OFFSETS:
            for j in range(7):
                arm.data.qpos[:] = q
                theta = float(angles[j]+delta)
                if not arm.limits[j, 0] <= theta <= arm.limits[j, 1]:
                    continue
                if not (ik.edge_check or arm.can_execute_from)(q, j+1, theta):
                    continue
                arm.data.qpos[j] = np.deg2rad(theta)
                path = ik.order(target)
                if path and path[0][0] != j+1:
                    return [(j+1, theta)]+path
    finally:
        arm.data.qpos[:] = q
        mj.mj_forward(arm.model, arm.data)
    return None


def plan(env, method, seed, network=None, temperature=.35, *, edge_check=None):
    arm = env.arm
    if edge_check is not None and method not in ("rrt", "detour", "fixed") and not method.startswith("ik"):
        raise ValueError("Custom edge checks require IK ordering, detour or RRT")
    if env.distance <= TOLERANCE:
        return []
    ik = IKSolver(arm, edge_check=edge_check)
    rng = np.random.default_rng(seed)
    if method in ("astar", "rrt", "detour"):
        target = next((q for _, q in ik.candidates(rng)), None)
        if target is None:
            return None
        if method == "detour":
            path = ik.order(target)
            return detour(ik, target) if path is None else path
        return (astar(arm, target) if method == "astar" else
                connect(arm, target, rng, edge_check=edge_check))
    if method == "fixed" or method.startswith("ik"):
        attempts = 1 if method == "fixed" else int(method[2:])
        return ik.plan(seed, 32, attempts, fixed=method == "fixed")[0]
    if method == "combined":
        direct, _ = ik.plan(seed, 32)
        if direct is not None:
            return direct

    from .beam import AdaptivePolicy, BeamPolicy
    if method in ("geometric", "learned"):
        agent = BeamPolicy(env, None if method == "geometric" else network)
    else:
        agent = AdaptivePolicy(env, network)
    path = []
    while env.distance > env.tolerance and len(path) < env.horizon:
        action, _, _ = agent.choose(rng, None, temperature, True)
        if action is None:
            return None
        _, _, _, _, info = env.step(action)
        if info["collision"]:
            raise RuntimeError("Prechecked candidate collided during execution")
        path.append(info["command"])
    if method == "phase10" or env.distance <= TOLERANCE:
        return path
    if env.distance > env.tolerance:
        return None
    finish, _ = ik.plan(seed, 32-len(path), spread=4.)
    return path+finish if finish is not None else None
