"""Parameterized actions: choose one joint, then one bounded absolute angle."""
import math

import numpy as np
import torch
from torch.distributions import Categorical, Normal

from .ppo import Backbone, layer

FORMAT = "arm7-hybrid-v1"


class HybridActorCritic(Backbone):
    format = FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.joint_head = layer(256, 7, .01)
        self.mean_head = layer(256, 7, .01)
        self.scale_head = layer(256, 7, .01)
        self.critic = layer(256, 1, 1.)

    def forward(self, obs):
        h = self.trunk(self.inputs(obs))
        logits = self.joint_head(h)
        mu = self.mean_head(h)
        log_std = (self.scale_head(h) - .5).clamp(-3.5, .25)
        return logits, mu, log_std, self.critic(h).squeeze(-1)

    def bounded(self, obs, joint, z):
        """Map latent z to an absolute position in [-1,1] in the selected joint.

        Start near the current angle. One unit of z near midrange is ~30 degrees.
        The centre clamp permits inward motion even when starting on a limit.
        """
        lo, hi = self.limits[joint].unbind(-1)
        half = (hi - lo) * .5
        q = obs[..., :7].gather(-1, joint.unsqueeze(-1)).squeeze(-1) * 180.
        center = ((q - (hi + lo) * .5) / half).clamp(-.98, .98)
        return torch.tanh(torch.atanh(center) + z * (30. / half))

    def sample(self, obs):
        """CPU rollout. Store the latent draw for likelihoods, send only bounded angles."""
        logits, mu, log_std, value = self(obs)
        log_joint = logits.log_softmax(-1)
        j = torch.multinomial(log_joint.exp(), 1)
        mean = mu.gather(1, j)
        log_sigma = log_std.gather(1, j)
        noise = torch.randn_like(mean)
        z = mean + log_sigma.exp() * noise
        logp = log_joint.gather(1, j) - log_sigma - .5 * (noise.square() + math.log(2*math.pi))
        stored = torch.cat((j.float(), z), 1)
        u = self.bounded(obs, j[:, 0], z[:, 0])
        commands = (j[:, 0].numpy() + 1, u[:, None].numpy())
        return stored, logp[:, 0], value, commands

    def evaluate_actions(self, obs, actions):
        logits, mu, log_std, value = self(obs)
        joints = Categorical(logits=logits, validate_args=False)
        j = actions[:, :1].long()
        latent = Normal(mu.gather(1, j), log_std.gather(1, j).exp(), validate_args=False)
        # The angle transform depends only on the state and joint. Its Jacobian
        # cancels in the PPO ratio. Only the sampled joint contributes a density.
        logp = joints.log_prob(j[:, 0]) + latent.log_prob(actions[:, 1:])[:, 0]
        # Exploration bonus in latent coordinates, averaged over joint choices.
        conditional = log_std + .5 * math.log(2 * math.pi * math.e)
        ent = joints.entropy() + (joints.probs * conditional).sum(-1)
        return logp, ent, value


class HybridPolicy:
    def __init__(self, env, model, *, recover=False):
        if not env.hybrid:
            raise ValueError("Hybrid policy requires ReachEnv(hybrid=True)")
        self.env = env
        self.model = model.eval()
        from .recovery import Recovery
        self.recovery = Recovery() if recover else None

    @torch.inference_mode()
    def choose(self, rng, previous=None, temperature=1., guard=False):
        obs = torch.from_numpy(self.env._obs())
        logits, mean, log_std, _ = self.model(obs)
        scores = logits.numpy().astype(float)
        # At most six different angle proposals per joint. A collision rejects
        # that proposal, not the entire joint. With zero temperature use means.
        attempts = np.zeros(7, dtype=int)
        cap = 1 if temperature == 0 else 6
        stalled = guard and self.recovery and self.recovery.stalled(self.env)
        tried = False
        rejected = 0
        while np.isfinite(scores).any() and rejected < 42:
            if guard and self.recovery and not tried and (stalled or rejected >= 4):
                tried = True
                action, skipped = self.recovery.propose(self.env)
                rejected += skipped
                if action is not None:
                    return action, None, rejected
            if temperature == 0:
                j = int(np.argmax(scores))
                z = mean[j]
            else:
                p = np.exp((scores - scores.max()) / temperature)
                j = int(rng.choice(7, p=p/p.sum()))
                z = mean[j] + log_std[j].exp() * (rng.normal() * math.sqrt(temperature))
            u = self.model.bounded(obs, torch.tensor(j), z)
            action = (j + 1, u.reshape(1).numpy())
            if not guard or self.env.arm.can_execute(*self.env.command(action)):
                return action, None, rejected
            rejected += 1
            attempts[j] += 1
            if attempts[j] >= cap:
                scores[j] = -np.inf
        return None, None, rejected


def load_hybrid(env, path):
    checkpoint = torch.load(path, map_location="cpu", weights_only=True)
    return hybrid_policy(env, checkpoint)


def hybrid_policy(env, checkpoint):
    if checkpoint["format"] != FORMAT:
        raise ValueError("Expected an arm7 hybrid checkpoint")
    model = HybridActorCritic(env.arm.limits)
    if not torch.equal(model.limits, checkpoint["model"]["limits"]):
        raise ValueError("Incompatible robot joint limits")
    model.load_state_dict(checkpoint["model"])
    return HybridPolicy(env, model), checkpoint["temperature"]
