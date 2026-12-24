"""Phase 11 PPO. Pick an exact IK angle or a continuous correction on one joint."""
import math

import torch
from torch import nn
from torch.distributions import Categorical, Normal

from .ppo import layer


class IKActorCritic(nn.Module):
    format = "arm7-ik-v1"
    control_format = "arm7-ik-control-v1"
    blind_format = "arm7-ik-blind-v1"

    def __init__(self, limits):
        super().__init__()
        self.register_buffer("limits", torch.as_tensor(limits, dtype=torch.float32))
        self.trunk = nn.Sequential(layer(170, 128), nn.Tanh(), layer(128, 64), nn.Tanh())
        self.head = layer(64, 28, .02)
        self.critic = layer(64, 1, 1.)
        # Weight sharing helps generalize clearance and IK errors across joints.
        self.local = nn.Sequential(layer(7, 32), nn.Tanh(), layer(32, 4, .05))

    def features(self, obs):
        x = obs.clone()
        if self.format == self.blind_format:
            x[..., -21:] = 0.
        x[..., 10:13] = (obs[..., 10:13]-obs[..., 7:10])*2
        x[..., 53:81] *= 3
        x[..., 135:149] /= 75
        x[..., 156:163] *= 4
        return self.trunk(x)

    def value(self, obs):
        return self.critic(self.features(obs)).squeeze(-1)

    def forward(self, obs):
        h = self.features(obs)
        goal, delta, done = obs[..., -21:].chunk(3, -1)
        mask = done.bool()
        if self.format == self.blind_format:
            # Same target decoder and legal actions, no IK features in either head.
            goal = delta = done = torch.zeros_like(done)
        pos, neg = obs[..., 135:149].chunk(2, -1)
        risk = torch.where(delta > 0, pos, neg)
        features = torch.stack((goal, delta*4, done, pos/75, neg/75,
                                delta.abs()*4, (delta.abs()*180-risk).tanh()), -1)
        scores = self.head(h).unflatten(-1, (7, 4)) + self.local(features)
        direct, offset, mean, scale = scores.unbind(-1)
        # Exact commands have a point mass. The other seven choices sample a residual.
        logits = torch.cat((direct.masked_fill(mask, -torch.inf), offset-1.8), -1)
        return logits, mean, (scale-.5).clamp(-3.5, .25), self.critic(h).squeeze(-1)

    def bounded(self, obs, choice, z):
        j = choice % 7
        lo, hi = self.limits[j].unbind(-1)
        ref = obs[..., 149:156].gather(-1, j.unsqueeze(-1)).squeeze(-1)*180
        degrees = ref + torch.where(choice >= 7, z*30., 0.)
        return (2*(degrees-lo)/(hi-lo)-1).clamp(-1, 1)

    @staticmethod
    def distribution(logits, mean, scale, choice):
        j = (choice % 7).unsqueeze(-1)
        dist = Normal(mean.gather(-1, j).squeeze(-1),
                      scale.gather(-1, j).squeeze(-1).exp(), validate_args=False)
        return Categorical(logits=logits, validate_args=False), dist

    def sample(self, obs):
        logits, mean, scale, value = self(obs)
        choice = torch.multinomial(logits.softmax(-1), 1).squeeze(-1)
        discrete, residual = self.distribution(logits, mean, scale, choice)
        z = residual.sample()
        logp = discrete.log_prob(choice) + (choice >= 7)*residual.log_prob(z)
        u = self.bounded(obs, choice, z)
        action = ((choice % 7 + 1).numpy(), u[:, None].numpy())
        return torch.stack((choice.float(), z), -1), logp, value, action

    def evaluate_actions(self, obs, actions):
        logits, mean, scale, value = self(obs)
        choice, z = actions[:, 0].long(), actions[:, 1]
        discrete, residual = self.distribution(logits, mean, scale, choice)
        logp = discrete.log_prob(choice) + (choice >= 7)*residual.log_prob(z)
        ent = scale + .5*math.log(2*math.pi*math.e)
        return logp, discrete.entropy() + (discrete.probs[:, 7:]*ent).sum(-1), value
