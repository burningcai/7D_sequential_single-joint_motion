"""A shared linear softmax policy trained by Monte Carlo policy gradient."""
import numpy as np

from .env import JOINTS
from .efficiency import motion_flags

FEATURES = ("progress", "near_goal", "reach", "ball_risk", "floor_risk",
            "clearance", "coarse_motion", "reverse", "fine_progress")


class Policy:
    def __init__(self, env, weights=None):
        self.env = env
        self.weights = np.zeros(len(FEATURES)) if weights is None else np.array(weights, float)
        if self.weights.shape != (len(FEATURES),) or not np.isfinite(self.weights).all():
            raise ValueError("Invalid policy weights")
        model = env.arm.model
        self.radii = np.array([model.geom(f"g{i}").size[0] for i in range(1, 8)])
        self.moving = np.arange(8)[None, :] > JOINTS[:, None]

    def features(self, previous=None):
        """Predict geometry at half and full rotation. MuJoCo checks the actual arc."""
        arm = self.env.arm
        points = np.vstack((arm.data.xanchor, arm.tcp))
        pivot = points[JOINTS, None, :]
        axis = arm.data.xaxis[JOINTS, None, :]
        offsets = points - pivot
        perpendicular = offsets - axis * (axis * offsets).sum(-1, keepdims=True)
        tangent = np.cross(axis, offsets)
        delta = self.env.targets() - arm.degrees[JOINTS]
        angles = np.deg2rad(np.array([.5, 1.])[:, None] * delta)[:, :, None, None]
        # Rodrigues rotation of downstream anchors and TCP about the selected axis.
        shift = (np.cos(angles) - 1) * perpendicular + np.sin(angles) * tangent
        poses = points + shift * self.moving[None, :, :, None]
        dist = np.linalg.norm(poses[-1, :, -1] - arm.goal, axis=-1)
        # Closest point of each capsule centreline to the obstacle centre.
        start = poses[:, :, :-1]
        segment = poses[:, :, 1:] - start
        vec = arm.obstacle - start
        t = (segment * vec).sum(-1) / (segment * segment).sum(-1)
        diff = vec - t.clip(0, 1)[..., None] * segment
        surface = np.linalg.norm(diff, axis=-1) - self.radii - self.env.radius
        clearance = surface.min(axis=(0, 2))
        low = np.minimum(start[..., 2], poses[:, :, 1:, 2]) - self.radii
        floor = low.min(axis=(0, 2))
        reverse = np.zeros(len(delta))
        if previous is not None:
            joint, change = previous
            reverse = (JOINTS == joint - 1) & (delta * change < 0)
        x = np.column_stack((
            (self.env.distance - dist) / .12,
            np.exp(-dist / .08),
            dist <= self.env.tolerance,
            clearance <= .002,
            floor <= .002,
            clearance.clip(-.05, .05) / .05,
            np.abs(delta) / 30 * np.clip((self.env.distance - .12) / .20, 0, 1),
            reverse,
            np.tanh((self.env.distance - dist) / .04),
        ))
        return x, np.abs(delta) > 1e-8

    def choose(self, rng, previous=None, temperature=1.0, guard=False):
        x, valid = self.features(previous)
        logits = x @ self.weights
        logits[~valid] = -np.inf
        action, p, rejected = sample_action(self.env, logits, rng, temperature, guard)
        # Derivative of log pi(action|state) for unguarded training.
        score = None if p is None else (x[action] - p @ x) / temperature
        return action, score, rejected


def sample_action(env, logits, rng, temperature, guard):
    """Use the same sampling and optional MuJoCo pre-check for both policies."""
    rejected = 0
    while np.isfinite(logits).any():
        if temperature == 0:
            action, p = int(np.argmax(logits)), None
        else:
            p = np.exp((logits - logits.max()) / temperature)
            p /= p.sum()
            action = int(rng.choice(len(p), p=p))
        if not guard or env.arm.can_execute(int(JOINTS[action]) + 1, env.targets()[action]):
            return action, p, rejected
        logits[action] = -np.inf
        rejected += 1
    return None, None, rejected


def episode(env, policy, seed, rng, temperature=1., options=None, guard=False):
    _, info = env.reset(seed=seed, options=options)
    records, commands = [], []
    previous = None
    rejected = 0
    rotation = 0.
    micro_steps = reversals = 0
    blocked = False
    info.update(is_success=env.distance <= env.tolerance, collision=False)
    while not info["is_success"]:
        action, gradient, count = policy.choose(rng, previous, temperature, guard)
        rejected += count
        if action is None:
            blocked = True
            break
        before = env.arm.degrees
        _, reward, done, timeout, info = env.step(action)
        joint, target = info["command"]
        delta = float(env.arm.degrees[joint - 1] - before[joint - 1])
        micro, reverse = motion_flags(previous, joint, delta)
        micro_steps += micro
        reversals += reverse
        rotation += abs(delta)
        previous = (joint, delta)
        commands.append([joint, round(target, 8)])
        records.append((reward, gradient))
        if done or timeout:
            break
    recovery = getattr(policy, "recovery", None)
    result = dict(seed=seed, success=info["is_success"], collision=info["collision"],
                  recovery_steps=recovery.used if guard and recovery and env.steps else 0,
                  distance=info["distance"], steps=env.steps, commands=commands,
                  rejected=rejected, blocked=blocked, rotation_deg=float(rotation),
                  micro_steps=micro_steps, reversals=reversals,
                  time_s=float(env.arm.data.time),
                  goal=env.arm.goal.tolist(),
                  reward=sum(r for r, _ in records))
    if env.scene:
        result.update(angles=env.scene.initial, obstacles=env.scene.objects,
                      obstacle_count=len(env.scene.active))
    else:
        result["obstacle"] = env.arm.obstacle.tolist()
    return result, records


def update_batch(policy, trajectories, moments, iteration, lr):
    """REINFORCE with discounted returns, leave-one-episode-out baseline and Adam."""
    all_returns = []
    for trajectory in trajectories:
        value = 0.
        returns = []
        for r, _ in reversed(trajectory):
            value = r + .93 * value
            returns.append(value)
        all_returns.append(np.array(returns[::-1]))
    means = np.array([g.mean() for g in all_returns])
    gradients = []
    for trajectory, returns, mean in zip(trajectories, all_returns, means):
        baseline = (means.sum() - mean) / (len(means) - 1)
        scores = np.stack([s for _, s in trajectory])
        gradients.append((returns - baseline) @ scores)
    gradient = np.mean(gradients, axis=0)
    m, v = moments
    m[:] = .9 * m + .1 * gradient
    v[:] = .999 * v + .001 * gradient ** 2
    policy.weights += lr * (m / (1 - .9 ** iteration)) / (
        np.sqrt(v / (1 - .999 ** iteration)) + 1e-8)
