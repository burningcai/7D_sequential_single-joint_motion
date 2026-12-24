"""Optional geometric assistance for a stalled, pre-checked hybrid policy."""
from collections import deque

import numpy as np


class Recovery:
    def __init__(self):
        self.distances = deque(maxlen=4)
        self.used = 0

    def stalled(self, env):
        if env.steps == 0:
            self.distances.clear()
            self.used = 0
        self.distances.append(env.distance)
        return len(self.distances) == 4 and self.distances[0] - env.distance < .005

    def propose(self, env):
        """Project the goal onto each tool orbit, then try shorter arcs if needed."""
        arm = env.arm
        axis, pivot = arm.data.xaxis, arm.data.xanchor
        tip, goal = arm.tcp - pivot, arm.goal - pivot
        tangent = np.cross(axis, tip)
        radial = np.cross(tangent, axis)
        x = (radial * goal).sum(-1)
        y = (tangent * goal).sum(-1)
        best = np.rad2deg(np.arctan2(y, x))
        lo, hi = arm.limits.T
        q = arm.degrees
        delta = np.clip(best, np.maximum(lo - q, -45.), np.minimum(hi - q, 45.))
        trial = delta * np.array([1., .5, .25, .125])[:, None]
        theta = np.deg2rad(trial)[..., None]
        err = tip - goal + radial * (np.cos(theta) - 1) + tangent * np.sin(theta)
        distance = np.linalg.norm(err, axis=-1)
        rejected = 0
        for flat in np.argsort(distance, axis=None):
            k, j = np.unravel_index(flat, distance.shape)
            if distance[k, j] >= env.distance - .001 and distance[k, j] > env.tolerance:
                break
            u = 2 * (q[j] + trial[k, j] - lo[j]) / (hi[j] - lo[j]) - 1
            action = int(j) + 1, np.array([np.clip(u, -1, 1)], dtype=np.float32)
            if arm.can_execute(*env.command(action)):
                self.used += 1
                return action, rejected
            rejected += 1
        return None, rejected
