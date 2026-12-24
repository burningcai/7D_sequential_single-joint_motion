"""Discrete PPO. The network sees only the 16 observed numbers."""
from pathlib import Path

import numpy as np
import torch
from torch import nn
from torch.distributions import Categorical

from .env import JOINTS, STEPS
from .policy import sample_action

FORMAT = "arm7-ppo-v1"


def layer(inputs, outputs, gain=2.**.5):
    linear = nn.Linear(inputs, outputs)
    nn.init.orthogonal_(linear.weight, gain)
    nn.init.zeros_(linear.bias)
    return linear


class Backbone(nn.Module):
    """Identical state transform and feature extractor for both action spaces."""

    def __init__(self, limits):
        super().__init__()
        self.trunk = nn.Sequential(layer(16, 256), nn.Tanh(), layer(256, 256), nn.Tanh())
        self.register_buffer("limits", torch.as_tensor(limits, dtype=torch.float32))
        self.register_buffer("center", torch.tensor([.5, 0., .4]))

    def inputs(self, obs):
        # Express positions relative to the tool. Keep a useful signal near the goal.
        q, tcp, goal, obstacle = obs.split([7, 3, 3, 3], dim=-1)
        offset = goal - tcp
        direction = offset / (.06 + offset.norm(dim=-1, keepdim=True))
        return torch.cat([2 * q, (tcp - self.center) * 2, direction * 2,
                          (obstacle - tcp) * 3], dim=-1)

    def value(self, obs):
        return self.critic(self.trunk(self.inputs(obs))).squeeze(-1)


class ActorCritic(Backbone):
    format = FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.actor = layer(256, len(STEPS), .01)
        self.critic = layer(256, 1, 1.)
        self.register_buffer("steps", torch.tensor(STEPS, dtype=torch.float32))
        self.register_buffer("joints", torch.tensor(JOINTS, dtype=torch.long))

    def forward(self, obs):
        h = self.trunk(self.inputs(obs))
        q = obs[..., :7] * 180
        lo, hi = self.limits.unbind(-1)
        # Only mask limit-induced zero motion, never mask collisions while training.
        valid = torch.where(self.steps > 0, (q < hi - 1e-4)[..., self.joints],
                            (q > lo + 1e-4)[..., self.joints])
        logits = self.actor(h).masked_fill(~valid, -torch.inf)
        return logits, self.critic(h).squeeze(-1)

    def evaluate_actions(self, obs, actions):
        logits, value = self(obs)
        dist = Categorical(logits=logits, validate_args=False)
        return dist.log_prob(actions), dist.entropy(), value


class PPOPolicy:
    """Adapter for the shared demo/evaluation loop, with CPU inference."""

    def __init__(self, env, model):
        self.env = env
        self.model = model.eval()

    @torch.inference_mode()
    def choose(self, rng, previous=None, temperature=1., guard=False):
        logits, _ = self.model(torch.from_numpy(self.env._obs()))
        a, _, rejected = sample_action(self.env, logits.numpy().astype(float), rng,
                                       temperature, guard)
        return a, None, rejected


def save_checkpoint(path, model, steps, seed, temperature):
    state = {k: v.detach().cpu() for k, v in model.state_dict().items()}
    path = Path(path)
    tmp = path.with_suffix(".tmp")
    torch.save(dict(format=model.format, model=state, steps=steps, seed=seed,
                    temperature=temperature), tmp)
    tmp.replace(path)


def load_ppo(env, path):
    if env.hybrid:
        raise ValueError("Discrete checkpoint requires a discrete environment")
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return _discrete_policy(env, checkpoint)


def _discrete_policy(env, checkpoint):
    if checkpoint["format"] != FORMAT:
        raise ValueError("Expected an arm7 PPO checkpoint")
    model = ActorCritic(env.arm.limits)
    for key in ("limits", "steps", "joints"):
        if not torch.equal(getattr(model, key), checkpoint["model"][key]):
            raise ValueError(f"Incompatible robot or action definition: {key}")
    model.load_state_dict(checkpoint["model"])
    return PPOPolicy(env, model), checkpoint["temperature"]


def open_policy(path):
    """Create the correct action space from the checkpoint, independent of file name."""
    from .env import ReachEnv
    from .hybrid import FORMAT as HYBRID_FORMAT, hybrid_policy
    from .attention import (FORMAT as ATTENTION_FORMAT, ARC_FORMAT, HISTORY_FORMAT, LINK_FORMAT,
                            attention_policy)
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    if checkpoint["format"] in (ATTENTION_FORMAT, LINK_FORMAT, HISTORY_FORMAT, ARC_FORMAT):
        env = ReachEnv(hybrid=True, multi=True, clearance=checkpoint["format"] != ATTENTION_FORMAT,
                         history=checkpoint["format"] in (HISTORY_FORMAT, ARC_FORMAT),
                         arc=checkpoint["format"] == ARC_FORMAT)
        return env, *attention_policy(env, checkpoint)
    hybrid = checkpoint["format"] == HYBRID_FORMAT
    env = ReachEnv(hybrid=hybrid)
    loader = hybrid_policy if hybrid else _discrete_policy
    return env, *loader(env, checkpoint)


def advantages(reward, value, done, last_value, gamma, gae_lambda):
    """GAE over [time, env]. Timeouts have their bootstrap added to reward first."""
    result = torch.empty_like(reward)
    gae = torch.zeros_like(last_value)
    following = last_value
    for t in reversed(range(len(reward))):
        carry = gamma * (~done[t]).float()
        delta = reward[t] + carry * following - value[t]
        gae = delta + carry * gae_lambda * gae
        result[t] = gae
        following = value[t]
    return result, result + value


def update(model, optimizer, batch, args):
    obs, actions, old_logp, adv, returns = batch
    adv = (adv - adv.mean()) / (adv.std(unbiased=False) + 1e-8)
    stats = []
    for _ in range(args.epochs):
        order = torch.randperm(len(obs), device=obs.device)
        for idx in order.split(args.minibatch):
            logp, ent, value = model.evaluate_actions(obs[idx], actions[idx])
            delta = logp - old_logp[idx]
            ratio = delta.exp()
            clipped = ratio.clamp(1 - args.clip, 1 + args.clip)
            actor = -torch.minimum(ratio * adv[idx], clipped * adv[idx]).mean()
            critic = .5 * (value - returns[idx]).square().mean()
            entropy = ent.mean()
            loss = actor + .5 * critic - args.entropy * entropy
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), .5)
            optimizer.step()
            with torch.no_grad():
                kl = (ratio - 1 - delta).mean()
                frac = ((ratio - 1).abs() > args.clip).float().mean()
                stats.append(torch.stack((actor, critic, entropy, kl, frac)))
    values = torch.stack(stats).mean(0).cpu().tolist()
    if not np.isfinite(values).all():
        raise FloatingPointError("Non-finite PPO update")
    return dict(zip(("actor_loss", "critic_loss", "entropy", "approx_kl", "clip_fraction"),
                    values))
