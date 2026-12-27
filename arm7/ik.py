"""Position-only IK and verified one-joint-at-a-time paths. Public angles in degrees."""
import mujoco as mj
import numpy as np

TOLERANCE = 0.001
ATTEMPTS = 8


def augment(obs, q, reference):
    ref = reference if reference is not None else q
    delta = ref - q
    return np.concatenate((obs, ref/180., delta/180., np.abs(delta) < 1e-4)).astype(np.float32)


class IKSolver:
    """Keep all optimizer iterates and path trials separate from the live arm."""

    def __init__(self, arm, *, edge_check=None):
        self.arm = arm
        self.edge_check = edge_check
        self.data = mj.MjData(arm.model)
        self.site = arm.model.site("tcp").id
        self.jac = np.empty((3, arm.model.nv))

    def _sync(self):
        self.data.mocap_pos[:] = self.arm.data.mocap_pos
        self.data.mocap_quat[:] = self.arm.data.mocap_quat

    def solve(self, guess):
        """Damped least squares with a joint-limit projection. Only the endpoint is tested."""
        self._sync()
        m, d = self.arm.model, self.data
        lo, hi = m.jnt_range.T
        q = np.clip(np.deg2rad(guess), lo, hi)
        goal = self.arm.goal
        damping = .03**2 * np.eye(3)
        for _ in range(81):
            d.qpos[:] = q
            self.arm.check_position(d)
            error = goal - d.site_xpos[self.site]
            if np.linalg.norm(error) <= TOLERANCE:
                if d.ncon:
                    return None
                return np.clip(np.rad2deg(q), *self.arm.limits.T)
            mj.mj_jacSite(m, d, self.jac, None, self.site)
            dq = self.jac.T @ np.linalg.solve(self.jac @ self.jac.T + damping, error)
            q = np.clip(q + dq / max(1., np.max(np.abs(dq)) / .22), lo, hi)
        return None

    def candidates(self, rng, attempts=ATTEMPTS, spread=25.):
        start = self.arm.degrees
        for index in range(attempts):
            if self.arm.meter is not None:
                self.arm.meter.attempts += 1
            guess = start if not index else start + rng.normal(0, spread, start.size)
            solution = self.solve(guess)
            if solution is not None:
                if self.arm.meter is not None:
                    self.arm.meter.endpoints += 1
                yield index + 1, solution

    def order(self, target, budget=7, fixed=False):
        """DFS on joint subsets. Every visited subset determines a unique pose."""
        arm = self.arm
        start = arm.data.qpos.copy()
        end = np.deg2rad(target)
        if end.shape != start.shape or not np.isfinite(end).all():
            raise ValueError(f"Expected {start.size} finite joint angles")
        active = [j for j in range(start.size) if abs(end[j]-start[j]) > 1e-12]
        if len(active) > budget:
            return None
        seen = set()

        def search(mask, path):
            if len(path) == len(active):
                return path
            if mask in seen:
                return None
            seen.add(mask)
            if arm.meter is not None:
                arm.meter.expand()
            q = [end[j] if mask & (1 << j) else start[j] for j in range(start.size)]
            for j in active:
                if mask & (1 << j):
                    continue
                cmd = (j+1, float(target[j]))
                if (self.edge_check or arm.can_execute_from)(q, *cmd):
                    result = search(mask | (1 << j), path + [cmd])
                    if result is not None:
                        return result
                if fixed:
                    return None
            return None

        return search(0, [])

    def plan(self, seed, budget, attempts=ATTEMPTS, spread=25., fixed=False):
        for index, target in self.candidates(np.random.default_rng(seed), attempts, spread):
            path = self.order(target, budget, fixed)
            if path is not None:
                return path, index
        return None, None
