"""Short, collision-checked queues planned in a private MuJoCo data object."""
import copy
from dataclasses import dataclass
from time import perf_counter

import mujoco as mj
import numpy as np
import torch

from .controller import Collision
from .efficiency import MotionCosts, motion_flags
from .scene import OBS_DIM, LINK_OBS_DIM


@dataclass
class Node:
    q: np.ndarray
    history: np.ndarray
    distance: float
    obs: np.ndarray
    path: tuple = ()
    reward: float = 0.
    score: float = 0.


def sandbox(env):
    """Reuse read-only geometry, isolate controller state, history and callbacks."""
    sim = copy.copy(env)
    sim.arm = copy.copy(env.arm)
    sim.arm.data = mj.MjData(env.arm.model)
    sim.arm._probe = mj.MjData(env.arm.model)
    sim.history = copy.deepcopy(env.history)
    sim.scene = copy.copy(env.scene)
    sim.scene.arm = sim.arm
    sim.arc = copy.copy(env.arc)
    sim.arc.scene = sim.scene
    sim.on_frame = None
    return sim


def candidates(arm, logits, means, step):
    """Blend PPO, closest tool-orbit points and rotating detour directions."""
    q = arm.degrees
    lo, hi = arm.limits.T
    axis, pivot = arm.data.xaxis, arm.data.xanchor
    offset, goal = arm.tcp - pivot, arm.goal - pivot
    tangent = np.cross(axis, offset)
    radial = np.cross(tangent, axis)
    best = np.arctan2((goal*tangent).sum(1), (goal*radial).sum(1))
    best = np.clip(best, np.deg2rad(np.maximum(lo-q, -55)), np.deg2rad(np.minimum(hi-q, 55)))
    error = offset-goal + radial*(np.cos(best)-1)[:, None] + tangent*np.sin(best)[:, None]
    order = np.argsort((error*error).sum(1))
    rank = np.argsort(-logits) if logits is not None else order
    policy = (lo + (means.astype(float)+1)*.5*(hi-lo)
              if means is not None else q + np.rad2deg(best))
    proposals = [(j, policy[j]) for j in rank[:3]] if means is not None else []
    proposals += [(j, q[j]+np.rad2deg(best[j])) for j in order[:2]]
    proposals.append((rank[0], (q[rank[0]] + policy[rank[0]])*.5))
    # Reverse or turn a different axis even when immediate distance increases.
    for k in range(7):
        j = (step + 3*k) % 7
        sign = 1 if policy[j] < q[j] else -1
        proposals.append((j, q[j] + sign*(20 if k % 2 else 35)))
    proposals.extend((j, policy[j]) for j in rank[3:])
    chosen = []
    for j, target in proposals:
        target = min(hi[j], max(lo[j], target))
        if abs(target-q[j]) < .05 or any(a == j and abs(t-target) < .3 for a, t in chosen):
            continue
        chosen.append((j, target))
        u = 2*(target-lo[j])/(hi[j]-lo[j]) - 1
        yield int(j)+1, np.array([np.clip(u, -1., 1.)], np.float32)
        if len(chosen) == 8:
            break


class BeamPolicy:
    """Expand a common proposal set. Depth 1 is the matched one-step baseline."""
    def __init__(self, env, model, depth=3, width=8, gamma=.97):
        if not env.arc or depth not in range(1, 6) or width < 1:
            raise ValueError("Use an arc policy, depth 1..5 and positive width")
        self.env, self.model = env, model.eval() if model is not None else None
        self.depth, self.width, self.gamma = depth, width, gamma
        self.costs = MotionCosts()
        self.pending = []
        self.times = []
        self.expanded = 0
        self.expected = None

    @torch.inference_mode()
    def plan(self):
        env = self.env
        sim = sandbox(env)
        a = sim.arm
        d = a.data
        d.mocap_pos[:] = env.arm.data.mocap_pos
        root = Node(env.arm.data.qpos.copy(), env.history.rows.copy(), env.distance, env._obs())
        live = [root]
        rejected = 0
        remaining = env.horizon - env.steps
        for level in range(min(remaining, self.depth)):
            if self.model is None:
                logits = [None] * len(live)
                means = [None] * len(live)
            else:
                batch = torch.from_numpy(np.stack([n.obs for n in live]))
                logits, mu, _, _ = self.model(batch)
                logits = logits.numpy()
                joints = torch.arange(7).expand(len(live), -1)
                means = torch.stack([self.model.bounded(batch, joints[:, i], mu[:, i])
                                     for i in range(7)], dim=1).numpy()
            children, wins = [], []
            seen = set()
            for parent, scores, angles in zip(live, logits, means):
                if a.meter is not None:
                    a.meter.expand()
                d.qpos[:] = parent.q
                mj.mj_fwdPosition(a.model, d)
                actions = list(candidates(a, scores, angles, env.steps+level))
                old = parent.history[0]
                prev = (int(old[:7].argmax())+1, old[7]*30) if old[:7].any() else None
                for action in actions:
                    self.expanded += 1
                    joint, target = sim.command(action)
                    d.qpos[:] = parent.q
                    d.time = 0.
                    try:
                        a.execute([(joint, target)])
                    except Collision:
                        rejected += 1
                        continue
                    key = d.qpos.round(4).tobytes()
                    if key in seen:
                        continue
                    seen.add(key)
                    dist = float(np.linalg.norm(a.tcp-a.goal))
                    success = dist <= env.tolerance
                    delta = target - np.rad2deg(parent.q[joint-1])
                    progress = parent.distance - dist
                    sim.history.rows[:] = parent.history
                    stall = sim.history.record(joint, delta, progress)
                    obs = sim._obs()
                    gap = float(obs[OBS_DIM:LINK_OBS_DIM-14].min())
                    micro, reverse = motion_flags(prev, joint, delta)
                    cost = self.costs.penalty(abs(delta), d.time, micro, reverse, success, False, gap)
                    reward = 10*progress - .04 - cost + (4. if success else -stall)
                    child = Node(d.qpos.copy(), sim.history.rows.copy(), dist, obs,
                                 parent.path + (action,), parent.reward + self.gamma**level*reward)
                    (wins if success else children).append(child)
            if wins:
                return max(wins, key=lambda n: n.reward).path, rejected
            if not children:
                return live[0].path, rejected
            values = (self.model.value(torch.from_numpy(np.stack([n.obs for n in children]))).numpy()
                      if self.model is not None else np.zeros(len(children)))
            for child, value in zip(children, values):
                child.score = child.reward + (self.gamma**(level+1)*float(value)
                                              if level+1 < remaining else 0.)
            live = sorted(children, key=lambda n: -n.score)[:self.width]
        return live[0].path, rejected

    def choose(self, rng, previous=None, temperature=1., guard=True):
        if not guard:
            raise ValueError("Search always checks candidate motions")
        env = self.env
        if not env.steps or self.expected is None or not np.allclose(
                env.arm.degrees, self.expected, rtol=0., atol=1e-7):
            self.pending.clear()
        rejected = 0
        if not self.pending:
            start = perf_counter()
            path, rejected = self.plan()
            self.times.append(perf_counter()-start)
            self.pending = list(path)
        if not self.pending:
            return None, None, rejected
        action = self.pending.pop(0)
        joint, target = env.command(action)
        if not env.arm.can_execute(joint, target):
            self.pending.clear()
            return None, None, rejected+1
        self.expected = env.arm.degrees.copy()
        self.expected[joint-1] = target
        return action, None, rejected


class AdaptivePolicy(BeamPolicy):
    """Use guarded policy inference until a stall, blocked action, or ten commands."""
    def __init__(self, env, model):
        super().__init__(env, model, depth=3)
        from .hybrid import HybridPolicy
        self.direct = HybridPolicy(env, model)
        self.switched_at = None

    def choose(self, rng, previous=None, temperature=1., guard=True):
        if not guard:
            raise ValueError("Adaptive planning requires collision pre-checks")
        if self.env.steps == 0:
            self.switched_at = None
        if self.switched_at is None:
            progress = self.env.history.rows[:, 8].sum() * .05
            stalled = self.env.steps >= 4 and progress < .01
            if self.env.steps < 10 and not stalled:
                action, _, rejected = self.direct.choose(rng, previous, temperature, guard)
                if action is not None and not rejected:
                    return action, None, 0
            else:
                rejected = 0
            self.switched_at = self.env.steps
        else:
            rejected = 0
        action, _, skipped = super().choose(rng, previous, temperature, guard)
        return action, None, rejected + skipped
