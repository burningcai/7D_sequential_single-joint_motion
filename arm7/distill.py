"""Imitate successful search queues, splitting training and validation by scene."""
import argparse
import json
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

from .plan_eval import PHASE9
from .ppo import open_policy, save_checkpoint
from .train import save


def replay(env, row):
    """Rebuild pre-action observations including history. Never label rejected proposals."""
    obs, _ = env.reset(options=row)
    examples = []
    for j, target in row["commands"]:
        lo, hi = env.arm.limits[j-1]
        u = 2*(target-lo)/(hi-lo) - 1
        examples.append((obs, j-1, target))
        obs, _, terminal, timeout, info = env.step((j, np.array([u], np.float32)))
        if terminal or timeout:
            if not info["is_success"] or len(examples) != len(row["commands"]):
                raise ValueError(f"Invalid teacher trajectory at seed {row['seed']}")
            return examples
    raise ValueError(f"Incomplete demonstration at seed {row['seed']}")


def examples(env, path, device):
    train, valid, used = [], [], set()
    with path.open(encoding="utf-8") as f:
        for line in f:
            r = json.loads(line)
            if r["mode"] != "d3" or not r["success"]:
                continue
            seed = r["seed"]
            if seed in used:
                raise ValueError(f"Duplicate demonstration seed {seed}")
            used.add(seed)
            (valid if seed % 10 == 0 else train).extend(replay(env, r))
    if not train or not valid:
        raise ValueError("Need successful training and validation demonstrations")

    def tensors(data):
        x, j, y = zip(*data)
        return (torch.as_tensor(np.stack(x), device=device), torch.tensor(j, device=device),
                torch.tensor(y, device=device, dtype=torch.float32))
    stats = dict(train_scenes=sum(s % 10 != 0 for s in used),
                 validation_scenes=sum(s % 10 == 0 for s in used),
                 train_steps=len(train), validation_steps=len(valid))
    return tensors(train), tensors(valid), stats


def objective(model, batch, reference):
    x, joint, target = batch
    logits, mu, scale, value = model(x)
    z = mu.gather(1, joint[:, None]).squeeze(1)
    lo, hi = model.limits[joint].unbind(-1)
    angle = lo + (hi-lo)*(.5 + .5*model.bounded(x, joint, z))
    # Match continuous commands in degrees even if they lie near a joint limit.
    ce = F.cross_entropy(logits, joint)
    regression = F.smooth_l1_loss((angle-target)/15., torch.zeros_like(angle))
    old_logits, old_mu, old_scale, old_value = reference
    keep = F.kl_div(logits.log_softmax(1), old_logits.softmax(1), reduction="batchmean")
    keep = keep + (mu-old_mu).square().mean() + (scale-old_scale).square().mean()
    loss = ce + 2.*regression + .25*keep + .05*(value-old_value).square().mean()
    return loss, torch.stack((ce + 2.*regression, (logits.argmax(1) == joint).float().mean(),
                              (angle-target).abs().mean()))


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--init", type=Path, default=PHASE9)
    p.add_argument("--data", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--epochs", type=int, default=10)
    p.add_argument("--lr", type=float, default=.00015)
    p.add_argument("--seed", type=int, default=100234)
    p.add_argument("--device", choices=["cuda", "cpu"], default="cuda")
    args = p.parse_args()
    if args.epochs < 1 or args.lr <= 0:
        p.error("Positive epochs and learning rate required")
    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    env, parent, temperature = open_policy(args.init)
    if not env.arc:
        p.error("Expected an arc policy")
    args.output.mkdir(parents=True, exist_ok=False)
    train, valid, stats = examples(env, args.data, args.device)
    model = parent.model.to(args.device)
    with torch.no_grad():
        old = model(train[0])
        ref = model(valid[0])
    opt = torch.optim.Adam(model.parameters(), lr=args.lr, eps=1e-5)
    report = dict(stats, init=str(args.init), data=str(args.data), lr=args.lr, seed=args.seed,
                  epochs=args.epochs, device=args.device, history=[])
    best = float("inf")
    for epoch in range(args.epochs+1):
        if epoch:
            model.train()
            for idx in torch.randperm(len(train[0]), device=args.device).split(256):
                loss, _ = objective(model, tuple(t[idx] for t in train), tuple(t[idx] for t in old))
                opt.zero_grad(set_to_none=True)
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
                opt.step()
        model.eval()
        with torch.no_grad():
            score, accuracy, mae = objective(model, valid, ref)[1].tolist()
        report["history"].append(dict(epoch=epoch, loss=score, joint_accuracy=accuracy,
                                      teacher_joint_mae_deg=mae))
        if score < best:
            best = score
            report["best_epoch"] = epoch
            save_checkpoint(args.output/"policy.pt", model, epoch*len(train[0]), args.seed, temperature)
        print(epoch, f"validation {score:.4f} joint {accuracy:.1%} angle {mae:.2f} deg", flush=True)
    save(args.output/"distillation.json", report)


if __name__ == "__main__":
    main()
