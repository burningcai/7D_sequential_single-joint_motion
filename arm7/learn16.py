"""Supervised multihead MLP. NumPy deployment has no Torch startup or device transfers."""
import argparse
from pathlib import Path

import numpy as np

from .audit12 import write_json
from .guide16 import Hint
from .teacher16 import features

OFFSETS = np.array([1.5, 4., 8., 15., 25., 45., 75.])
BINS = 2*len(OFFSETS)+3
OUTPUT = 7 + 7*BINS + 7*7*3


def angles(a, b):
    """Absolute degree proposals relative to the direct interval."""
    return np.concatenate((min(a, b)-OFFSETS, max(a, b)+OFFSETS,
                           a+(b-a)*np.array([.25, .5, .75])))


def angle_classes(x, joint, target):
    result = []
    for obs, j, t in zip(x, joint, target):
        a, b = obs[j]*180., obs[j+7]*180.
        if min(a, b) <= t <= max(a, b):
            result.append(BINS-3+np.argmin(abs(angles(a, b)[-3:]-t)))
        else:
            result.append(np.argmin(abs(angles(a, b)[:-3]-t)))
    return np.asarray(result, dtype=np.int64)


def unpack(y):
    return y[:7], y[7:7+7*BINS].reshape(7, BINS), y[7+7*BINS:].reshape(7, 7, 3)


class Predictor:
    def __init__(self, path):
        with np.load(path, allow_pickle=False) as data:
            self.mean, self.std = data["mean"], data["std"]
            self.prior = data["prior"].tolist()
            self.layers = [(data[f"w{i}"], data[f"b{i}"]) for i in range(4)]

    def __call__(self, obs):
        x = (obs-self.mean)/self.std
        for i, (w, b) in enumerate(self.layers):
            x = np.einsum("ij,j->i", w, x)+b
            if i < 3:
                x = x/(1+np.exp(-np.clip(x, -50., 50.)))
        return unpack(x)

    def hint(self, p, mode):
        if mode == "frequency":
            return Hint(tuple(i for i in self.prior if i in p.bits))
        joint, angle, phases = self(features(p))
        order = tuple(int(i) for i in np.argsort(-joint) if i in p.bits)
        if mode == "mlp" or not order:
            return Hint(order)
        j = order[0]
        a, b = p.start[j], p.goal[j]
        lo, hi = p.arm.limits[j]
        proposals = angles(a, b)
        x = next((float(proposals[i]) for i in np.argsort(-angle[j])
                  if lo <= proposals[i] <= hi and min(abs(proposals[i]-a), abs(proposals[i]-b)) > 1e-8), None)
        if mode == "distribution":
            return Hint(order, x, refine=True)
        labels = phases[j].argmax(1)
        before = sum(1 << k for k in p.bits if k != j and labels[k] == 0)
        restore = p.active ^ sum(1 << k for k in p.bits if k != j and labels[k] == 2)
        return Hint(order, x, (before, restore), refine=True)


def diagnostics(model, valid):
    with np.load(valid, allow_pickle=False) as d:
        pred = [model(x) for x in d["x"]]
        matrix = np.zeros((7, 7), dtype=int)
        correct = 0
        for (scores, _, phase), label, target in zip(pred, d["joint"], d["phases"]):
            matrix[label, scores.argmax()] += 1
            correct += int(np.all((phase[label].argmax(1) == target) | (target == -100)))
        return dict(true_by_pred=matrix.tolist(), complete_timing_given_joint=correct,
                    count=len(pred), joint_accuracy=float(matrix.trace()/len(pred)))


def train(root, output, seed, epochs):
    import torch
    from torch import nn
    from torch.nn.functional import cross_entropy

    torch.set_num_threads(2)
    torch.manual_seed(seed)
    output.mkdir(parents=True, exist_ok=False)
    with np.load(root/"train.npz") as batch:
        mu, std = batch["x"].mean(0), np.maximum(batch["x"].std(0), .02)

    def tensors(name):
        with np.load(root/(name+".npz")) as d:
            labels = angle_classes(d["x"], d["joint"], d["angle"])
            return tuple(torch.from_numpy(t) for t in ((d["x"]-mu)/std, d["joint"].astype(np.int64),
                                                       labels, d["phases"].astype(np.int64)))

    training, valid = tensors("train"), tensors("valid")
    model = nn.Sequential(nn.Linear(103, 256), nn.SiLU(), nn.Linear(256, 256), nn.SiLU(),
                          nn.Linear(256, 128), nn.SiLU(), nn.Linear(128, OUTPUT))
    optim = torch.optim.AdamW(model.parameters(), lr=.002)

    def loss(x, j, a, t):
        y = model(x)
        idx = torch.arange(len(x))
        joints = y[:, :7]
        angle = y[:, 7:7+7*BINS].reshape(-1, 7, BINS)[idx, j]
        phases = y[:, 7+7*BINS:].reshape(-1, 7, 7, 3)[idx, j]
        cost = (cross_entropy(joints, j) + .6*cross_entropy(angle, a)
                + .4*cross_entropy(phases.transpose(1, 2), t))
        return cost, joints, angle, phases

    history, best = [], float("inf")
    for epoch in range(1, epochs+1):
        total = 0.
        for idx in torch.randperm(len(training[0])).split(128):
            optim.zero_grad()
            cost = loss(*(v[idx] for v in training))[0]
            cost.backward()
            optim.step()
            total += float(cost.detach())*len(idx)
        with torch.no_grad():
            cost, logits, angle, phases = loss(*valid)
            _, j, a, t = valid
            top = logits.topk(3).indices
            stats = dict(epoch=epoch, train=total/len(training[0]), valid=float(cost),
                         top1=float((top[:, 0]==j).float().mean()),
                         top3=float((top==j[:, None]).any(1).float().mean()),
                         angle_given_joint=float((angle.argmax(1)==a).float().mean()),
                         phase_given_joint=float((phases.argmax(2)==t)[t!=-100].float().mean()))
            history.append(stats)
            if stats["valid"] < best:
                best, chosen = stats["valid"], stats
                weights = dict(mean=mu, std=std, prior=training[1].bincount(minlength=7).argsort(descending=True).numpy())
                for i in range(4):
                    weights[f"w{i}"] = model[2*i].weight.detach().numpy()
                    weights[f"b{i}"] = model[2*i].bias.detach().numpy()
                np.savez_compressed(output/"joint.npz", **weights)
    majority = int(training[1].bincount().argmax())
    result = dict(seed=seed, majority_joint=majority+1,
                  majority_accuracy=float((valid[1]==majority).float().mean()), best=chosen, history=history)
    print(chosen)
    write_json(output/"training.json", result)
    write_json(output/"validation.json", diagnostics(Predictor(output/"joint.npz"), root/"valid.npz"))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--seed", type=int, default=1601)
    p.add_argument("--epochs", type=int, default=50)
    args = p.parse_args()
    if args.epochs < 1:
        p.error("Require at least one epoch")
    train(args.input, args.output, args.seed, args.epochs)


if __name__ == "__main__":
    main()
