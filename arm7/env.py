"""Goal-conditioned, single-joint reaching with one or more static obstacles."""
import gymnasium as gym
import numpy as np

from .controller import Arm, Collision
from .arc import ARC_DIM, ArcFeatures
from .history import HISTORY_DIM, MotionHistory
from .scene import LINK_OBS_DIM, OBS_DIM, Scene, make_arm

HOME = np.array([0., 35., 0., -65., 0., 40., 0.])
DELTAS = np.array([-30., -12., -4., 4., 12., 30.])
JOINTS = np.repeat(np.arange(7), len(DELTAS))
STEPS = np.tile(DELTAS, 7)


class ReachEnv(gym.Env):
    """One decision is one complete absolute angle command, or a collision stop."""

    def __init__(self, horizon=32, *, hybrid=False, multi=False, clearance=False, history=False,
                 arc=False):
        if arc and not history:
            raise ValueError("Arc features require a history environment")
        if history and not (clearance and hybrid):
            raise ValueError("Motion history requires a hybrid clearance environment")
        self.history = MotionHistory() if history else None
        if clearance and not multi:
            raise ValueError("Link clearance requires a multi-obstacle scene")
        self.clearance = clearance
        self.arm = make_arm() if multi else Arm()
        self.scene = Scene(self.arm) if multi else None
        self.arc = ArcFeatures(self.scene) if arc else None
        self.horizon = horizon
        self.tolerance = float(self.arm.model.site("target").size[0])
        self.radius = float(self.arm.model.geom("ball").size[0])
        self.hybrid = hybrid
        # A normalized absolute angle lets each joint use its full, distinct range.
        if hybrid:
            self.action_space = gym.spaces.Tuple((
                gym.spaces.Discrete(7, start=1),
                gym.spaces.Box(-1., 1., (1,), np.float32),
            ))
        else:
            self.action_space = gym.spaces.Discrete(len(JOINTS))
        # Normalized joint angles, TCP, target, obstacle centre. Positions in metres.
        bounds = np.array([1.] * 7 + [2.] * 3 + [np.finfo(np.float32).max] * 6,
                          dtype=np.float32)
        self.observation_space = gym.spaces.Box(-bounds, bounds, dtype=np.float32)
        if multi:
            dim = LINK_OBS_DIM if clearance else OBS_DIM
            if history:
                dim += HISTORY_DIM
            if arc:
                dim += ARC_DIM
            self.observation_space = gym.spaces.Box(-np.finfo(np.float32).max,
                                                    np.finfo(np.float32).max,
                                                    (dim,), np.float32)
        self.on_frame = None

    def set_level(self, level):
        if self.scene is None or level not in (1, 2, 3, 4):
            raise ValueError("Use a multi-obstacle environment and a level in 1..4")
        self.scene.level = level

    def _obs(self):
        a = self.arm
        obstacles = self.scene.tokens.ravel() if self.scene else a.obstacle
        if self.clearance:
            obstacles = np.concatenate((obstacles, self.scene.link_features()))
        if self.history:
            obstacles = np.concatenate((obstacles, self.history.rows.ravel()))
        if self.arc:
            obstacles = np.concatenate((obstacles, self.arc.observe()))
        return np.concatenate((a.degrees / 180, a.tcp, a.goal, obstacles)).astype(np.float32)

    def _sample(self):
        # A feasible goal configuration is known, but not supplied to the policy.
        rng, arm = self.np_random, self.arm
        arm.reset(HOME)
        start = arm.tcp
        for _ in range(200):
            q = HOME + rng.uniform(-1, 1, 7) * [65, 32, 45, 50, 45, 42, 50]
            try:
                arm.reset(q)
                goal = arm.tcp
                if goal[2] < .12 or np.linalg.norm(goal - start) < .32:
                    continue
                ball = start + rng.uniform(.32, .68) * (goal - start)
                ball += rng.normal(0, .09, 3)
                if ball[2] <= self.radius or np.linalg.norm(goal - ball) < self.radius + .07:
                    continue
                arm.reset(q, goal, ball)
                arm.reset(HOME, goal, ball)
                return
            except Collision:
                continue
        raise RuntimeError("Could not sample a collision-free start and goal")

    def reset(self, *, seed=None, options=None):
        super().reset(seed=seed)
        if self.scene and options:
            self.scene.place(options.get("angles", HOME), options["goal"], options["obstacles"])
        elif self.scene:
            self.scene.sample(self.np_random, HOME)
        elif options:
            self.arm.reset(options.get("angles", HOME), options["goal"], options["obstacle"])
        else:
            self._sample()
        self.steps = 0
        if self.arc:
            self.arc.reset()
        if self.history:
            self.history.reset()
        self.distance = float(np.linalg.norm(self.arm.goal - self.arm.tcp))
        return self._obs(), {"distance": self.distance}

    def targets(self):
        # Every discrete action resolves to a real absolute angle in joint limits.
        lo, hi = self.arm.limits.T
        return np.clip(self.arm.degrees[JOINTS] + STEPS, lo[JOINTS], hi[JOINTS])

    def command(self, action):
        if not self.action_space.contains(action):
            raise ValueError(f"Invalid action {action}")
        if self.hybrid:
            joint, fraction = action
            lo, hi = self.arm.limits[int(joint) - 1]
            return int(joint), float(lo + (hi - lo) * (.5 + .5 * float(fraction[0])))
        return int(JOINTS[action]) + 1, float(self.targets()[action])

    def step(self, action):
        command = self.command(action)
        if self.history:
            joint = command[0]
            before = self.arm.degrees[joint - 1]
        collision = False
        try:
            self.arm.execute([command], self.on_frame)
        except Collision:
            collision = True
        self.steps += 1
        dist = float(np.linalg.norm(self.arm.goal - self.arm.tcp))
        success = not collision and dist <= self.tolerance
        terminated = success or collision
        truncated = self.steps >= self.horizon and not terminated
        reward = 10 * (self.distance - dist) - .04 + 4 * success - 4 * collision
        info = dict(distance=dist, is_success=success, collision=collision, command=command)
        if self.history:
            delta = self.arm.degrees[joint - 1] - before
            cost = self.history.record(joint, delta, self.distance - dist)
            info["stall_cost"] = 0. if terminated else cost
        self.distance = dist
        return self._obs(), reward, terminated, truncated, info
