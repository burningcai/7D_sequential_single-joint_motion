"""Permutation-invariant obstacle encoding for the hybrid actor and critic."""
import torch
from torch import nn

from .hybrid import HybridActorCritic, HybridPolicy
from .arc import ARC_DIM, HORIZON_DEG
from .ppo import layer
from .history import HISTORY_DIM, WIDTH, WINDOW
from .scene import GAP_LIMIT, LINK_OBS_DIM, OBS_DIM, SLOTS

FORMAT = "arm7-attention-v1"
LINK_FORMAT = "arm7-clearance-v1"
HISTORY_FORMAT = "arm7-history-v1"
ARC_FORMAT = "arm7-arc-v1"
HISTORY_END = LINK_OBS_DIM + HISTORY_DIM


class AttentionActorCritic(HybridActorCritic):
    format = FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.query = layer(13, 32, 1.)
        self.encoder = nn.Sequential(layer(9, 32), nn.Tanh())
        self.key = layer(32, 32, .5)
        self.trunk[0] = layer(16 + 32, 256, .1)

    @torch.no_grad()
    def transfer(self, single):
        # Preserve the old pose, goal and relative-centre input channels.
        if type(single) is not HybridActorCritic or not torch.equal(self.limits, single.limits):
            raise ValueError("Expected a compatible single-obstacle hybrid model")
        state = single.state_dict()
        weight = state.pop("trunk.0.weight")
        self.load_state_dict(state, strict=False)
        self.trunk[0].weight[:, :16].copy_(weight)

    def encode(self, obs):
        base = obs[..., :13]
        tcp = base[..., 7:10]
        features = super().inputs(torch.cat((base, tcp), -1))[..., :13]
        tokens = obs[..., 13:].unflatten(-1, (SLOTS, 10))
        rel = tokens[..., :3] - tcp.unsqueeze(-2)
        shape = tokens[..., 3:6]
        valid = tokens[..., 9] > 0
        data = torch.cat((rel * 3, shape * 10, tokens[..., 6:9]), -1)
        embedding = self.encoder(data)
        query = self.query(features).unsqueeze(-2)
        score = (query * self.key(embedding)).sum(-1) / (32 ** .5)
        # Initial distance bias favours nearby surfaces. Learned scores can override it.
        score = score - 8 * (rel.abs() - shape).relu().norm(dim=-1)
        weights = score.masked_fill(~valid, -torch.inf).softmax(-1)
        values = torch.cat((rel * 3, embedding), -1)
        pooled = (weights.unsqueeze(-1) * values).sum(-2)
        return torch.cat((features, pooled), -1), weights

    def inputs(self, obs):
        return self.encode(obs)[0]


class ClearanceActorCritic(AttentionActorCritic):
    """Use whole-arm proximity and local directional features for each action."""
    format = LINK_FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.trunk[0] = layer(48 + 28, 256, .1)
        self.adjust = nn.Sequential(layer(5, 32), nn.Tanh(), layer(32, 3, 0.))

    @torch.no_grad()
    def transfer(self, parent):
        if type(parent) is not AttentionActorCritic or not torch.equal(self.limits, parent.limits):
            raise ValueError("Expected a compatible Phase 6 attention policy")
        state = parent.state_dict()
        w = state.pop("trunk.0.weight")
        self.load_state_dict(state, strict=False)
        self.trunk[0].weight.zero_()
        self.trunk[0].weight[:, :w.shape[1]].copy_(w)

    def encode(self, obs):
        features, weights = super().encode(obs[..., :OBS_DIM])
        gaps = obs[..., OBS_DIM:-14].unflatten(-1, (SLOTS, 7))
        valid = obs[..., 22:OBS_DIM:10].unsqueeze(-1) > 0
        near = (1. - gaps / GAP_LIMIT).masked_fill(~valid, 0.).square()
        pooled = (weights.unsqueeze(-1) * near).sum(-2)
        return torch.cat((features, pooled, near.amax(-2), obs[..., -14:]), -1), weights

    def forward(self, obs):
        logits, mu, scale, value = super().forward(obs)
        pos, neg = obs[..., LINK_OBS_DIM-14:LINK_OBS_DIM].chunk(2, dim=-1)
        # A shared learned correction for each joint. No action is masked.
        x = torch.stack((mu, scale, pos, neg, mu.relu()*pos + (-mu).relu()*neg), -1)
        dl, dm, ds = self.adjust(x).unbind(-1)
        return logits + dl, mu + dm, (scale + ds).clamp(-3.5, .25), value


class HistoryActorCritic(ClearanceActorCritic):
    """Condition both heads on recent motions and learn per-joint corrections."""
    format = HISTORY_FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.trunk[0] = layer(self.trunk[0].in_features + HISTORY_DIM, 256, .1)
        self.memory = nn.Sequential(layer(WINDOW * 4, 32), nn.Tanh(), layer(32, 3, 0.))

    @torch.no_grad()
    def transfer(self, parent):
        if type(parent) is not ClearanceActorCritic or not torch.equal(self.limits, parent.limits):
            raise ValueError("Expected a compatible Phase 7 clearance policy")
        state = parent.state_dict()
        state["trunk.0.weight"] = nn.functional.pad(state["trunk.0.weight"], (0, HISTORY_DIM))
        self.load_state_dict(state, strict=False)

    def encode(self, obs):
        features, weights = super().encode(obs[..., :LINK_OBS_DIM])
        return torch.cat((features, obs[..., LINK_OBS_DIM:HISTORY_END].tanh()), -1), weights

    def forward(self, obs):
        logits, mu, scale, value = super().forward(obs)
        history = obs[..., LINK_OBS_DIM:HISTORY_END].unflatten(-1, (WINDOW, WIDTH))
        selected = history[..., :7].transpose(-1, -2)
        motion = selected.unsqueeze(-1) * history[..., 7:].tanh().unsqueeze(-3)
        per_joint = torch.cat((selected, motion.flatten(-2)), -1)
        dl, dm, ds = self.memory(per_joint).unbind(-1)
        return logits + dl, mu + dm, (scale + ds).clamp(-3.5, .25), value


class ArcActorCritic(HistoryActorCritic):
    """Compare each joint's angle distribution with the estimated contact angles."""
    format = ARC_FORMAT

    def __init__(self, limits):
        super().__init__(limits)
        self.trunk[0] = layer(self.trunk[0].in_features + ARC_DIM, 256, .1)
        self.arc_head = nn.Sequential(layer(7, 32), nn.Tanh(), layer(32, 3, 0.))
        self.risk_gain = nn.Parameter(torch.tensor(2.))

    @torch.no_grad()
    def transfer(self, parent):
        if type(parent) is not HistoryActorCritic or not torch.equal(self.limits, parent.limits):
            raise ValueError("Expected a compatible Phase 8 history policy")
        state = parent.state_dict()
        state["trunk.0.weight"] = nn.functional.pad(state["trunk.0.weight"], (0, ARC_DIM))
        self.load_state_dict(state, strict=False)

    def encode(self, obs):
        features, weights = super().encode(obs)
        return torch.cat((features, 1. - obs[..., HISTORY_END:] / HORIZON_DEG), -1), weights

    def forward(self, obs):
        logits, mu, scale, value = super().forward(obs)
        pos, neg = obs[..., HISTORY_END:].chunk(2, dim=-1)
        # Expected target at the latent mean, using the same joint-limit map as bounded().
        lo, hi = self.limits.unbind(-1)
        half = (hi - lo) * .5
        q = obs[..., :7] * 180.
        center = ((q - (hi + lo) * .5) / half).clamp(-.98, .98)
        delta = half * (torch.atanh(center) + mu * (30. / half)).tanh() + (hi + lo) * .5 - q
        width = 2. + 15. * scale.exp()
        plus = ((delta - pos) / width).sigmoid() * (pos < HORIZON_DEG)
        minus = ((-delta - neg) / width).sigmoid() * (neg < HORIZON_DEG)
        previous = obs[..., LINK_OBS_DIM:LINK_OBS_DIM+7]
        x = torch.stack((mu, scale, 1.-pos/HORIZON_DEG, 1.-neg/HORIZON_DEG,
                         plus, minus, previous), -1)
        dl, dm, ds = self.arc_head(x).unbind(-1)
        # Soft preference only. No proposal is blocked or clipped to a proxy angle.
        logits = logits + dl - self.risk_gain * (plus + minus)
        return logits, mu + dm, (scale + ds).clamp(-3.5, .25), value


def attention_policy(env, checkpoint):
    network = ClearanceActorCritic if env.clearance else AttentionActorCritic
    if env.history:
        network = HistoryActorCritic
    if env.arc:
        network = ArcActorCritic
    if env.scene is None or checkpoint["format"] != network.format:
        raise ValueError("Expected an attention model and a multi-obstacle environment")
    model = network(env.arm.limits)
    if not torch.equal(model.limits, checkpoint["model"]["limits"]):
        raise ValueError("Incompatible joint limits")
    model.load_state_dict(checkpoint["model"])
    return HybridPolicy(env, model), checkpoint["temperature"]
