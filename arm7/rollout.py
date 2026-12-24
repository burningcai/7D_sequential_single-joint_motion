"""Windows-safe multiprocessing workers. Avoid loading CUDA in each simulator."""
from functools import partial

import gymnasium as gym
import numpy as np

from .env import ReachEnv
from .scene import LINK_OBS_DIM, OBS_DIM
from .efficiency import endpoint_clearance, motion_flags


class CollectStats(ReachEnv):
    def __init__(self, *, hybrid=False, costs=None, multi=False, clearance=False, history=False,
                 arc=False):
        super().__init__(hybrid=hybrid, multi=multi, clearance=clearance, history=history, arc=arc)
        self.costs = costs
        self.links = [self.arm.model.geom(f"g{i}").id for i in range(1, 8)]
        self.ball = self.arm.model.geom("ball").id

    def reset(self, **kwargs):
        obs, _ = super().reset(**kwargs)
        self.total = self.rotation = 0.
        self.previous = None
        self.micro = self.reversals = 0
        self.base_return = 0.
        self.stall_cost = self.stall_steps = 0
        if self.scene:
            self.episode_level = self.scene.level
        return obs, {}

    def step(self, action):
        before = self.arm.degrees
        start = self.arm.data.time
        obs, r, terminal, timeout, info = super().step(action)
        joint, _ = info["command"]
        delta = float(self.arm.degrees[joint - 1] - before[joint - 1])
        micro, reverse = motion_flags(self.previous, joint, delta)
        self.previous = joint, delta
        self.micro += micro
        self.reversals += reverse
        self.rotation += abs(delta)
        self.base_return += r
        if self.costs:
            obstacles = self.scene.active if self.scene else [self.ball]
            if self.clearance:
                gap = float(obs[OBS_DIM:LINK_OBS_DIM-14].min())
            else:
                gap = min(endpoint_clearance(self.arm, self.links, obstacle, self.costs.margin_m)
                          for obstacle in obstacles)
            r -= self.costs.penalty(abs(delta), self.arm.data.time - start, micro, reverse,
                                    info["is_success"], info["collision"], gap)
        if self.history:
            r -= info["stall_cost"]
            self.stall_cost += info["stall_cost"]
            self.stall_steps += int(info["stall_cost"] > 0)
        self.total += r
        stats = {}
        if terminal or timeout:
            stats = dict(success=float(info["is_success"]), collision=float(info["collision"]),
                         timeout=float(timeout), distance_m=self.distance, steps=self.steps,
                         rotation_deg=float(self.rotation), time_s=float(self.arm.data.time),
                         micro_steps=self.micro, reversals=self.reversals,
                         base_return=self.base_return, episode_return=self.total)
            if self.scene:
                stats.update(level=self.episode_level, obstacles=len(self.scene.active))
            if self.history:
                stats.update(stall_cost=self.stall_cost, stall_steps=self.stall_steps)
        return obs, r, terminal, timeout, stats


class IKEnv(CollectStats):
    """The control uses the current pose as anchor, without solving IK."""

    def __init__(self, *, control=False, **kwargs):
        from .ik import IKSolver, TOLERANCE
        super().__init__(hybrid=True, multi=True, clearance=True, history=True, arc=True, **kwargs)
        self.tolerance = TOLERANCE
        self.set_level(4)
        self.ik = IKSolver(self.arm)
        self.control = control
        self.observation_space = gym.spaces.Box(-np.inf, np.inf, (170,), np.float32)

    def augment(self, obs):
        from .ik import augment
        return augment(obs, self.arm.degrees, self.reference)

    def reset(self, **kwargs):
        obs, info = super().reset(**kwargs)
        seed = kwargs.get("seed")
        if seed is not None or not hasattr(self, "ik_rng"):
            self.ik_rng = np.random.default_rng(seed)
        self.reference = None
        if not self.control:
            self.reference = next((q for _, q in self.ik.candidates(self.ik_rng)), None)
        return self.augment(obs), info

    def step(self, action):
        obs, reward, terminal, timeout, info = super().step(action)
        if terminal or timeout:
            info["ik_found"] = float(self.reference is not None)
        return self.augment(obs), reward, terminal, timeout, info


def make_vector(count, hybrid=False, costs=None, multi=False, clearance=False, history=False,
                arc=False, ik=False, control=False):
    kwargs = dict(autoreset_mode=gym.vector.AutoresetMode.SAME_STEP)
    factory = partial(CollectStats, hybrid=hybrid, costs=costs, multi=multi, clearance=clearance,
                      history=history, arc=arc)
    if ik:
        factory = partial(IKEnv, control=control, costs=costs)
    if count == 1:
        return gym.vector.SyncVectorEnv([factory], **kwargs)
    return gym.vector.AsyncVectorEnv([factory] * count, context="spawn", **kwargs)


def collect(envs, obs, sampler, args):
    """Batch inference on CPU. Only transfer the finished rollout for optimization."""
    import torch
    from .ppo import advantages

    shape = (args.rollout, envs.num_envs)
    inputs = torch.empty((*shape, obs.shape[-1]))
    actions = torch.empty((*shape, 2)) if args.hybrid else torch.empty(shape, dtype=torch.long)
    logp, values, rewards = (torch.empty(shape) for _ in range(3))
    done = torch.empty(shape, dtype=torch.bool)
    stats = {}
    timeouts = []
    with torch.no_grad():
        for t in range(args.rollout):
            inputs[t] = torch.from_numpy(obs)
            if args.hybrid:
                actions[t], logp[t], values[t], chosen = sampler.sample(inputs[t])
            else:
                logits, values[t] = sampler(inputs[t])
                log_probs = logits.log_softmax(-1)
                a = torch.multinomial(log_probs.exp(), 1)
                actions[t] = a.squeeze(-1)
                logp[t] = log_probs.gather(1, a).squeeze(-1)
                chosen = actions[t].numpy()
            obs, r, terminal, truncated, info = envs.step(chosen)
            rewards[t] = torch.from_numpy(r)
            finished = terminal | truncated
            done[t] = torch.from_numpy(finished)
            if finished.any():
                for k, vs in info["final_info"].items():
                    if not k.startswith("_"):
                        stats.setdefault(k, []).extend(vs[finished])
            for i in np.flatnonzero(truncated & ~terminal):
                timeouts.append((t, int(i), info["final_obs"][i]))
        # The auto-reset observation belongs to the next episode. Bootstrap the
        # truncated transition from its own final observation, never from reset.
        if timeouts:
            ts, ids, last = zip(*timeouts)
            rewards[list(ts), list(ids)] += args.gamma * sampler.value(
                torch.from_numpy(np.stack(last)))
        last_value = sampler.value(torch.from_numpy(obs))
        adv, returns = advantages(rewards, values, done, last_value, args.gamma, args.gae_lambda)
    batch = [x.flatten(0, 1) for x in (inputs, actions, logp, adv, returns)]
    summary = {k: float(np.mean(v)) for k, v in stats.items()}
    summary["episodes"] = len(stats.get("success", []))
    return obs, batch, summary
