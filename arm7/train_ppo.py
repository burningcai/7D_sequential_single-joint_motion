"""Train or fine-tune a sequential arm policy without collision pre-checks."""
import argparse
import copy
from dataclasses import asdict
import json
from pathlib import Path
import time

from .curve import export_curve
from .efficiency import MotionCosts
from .rollout import make_vector


def parse_args(argv=None):
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--hybrid", action="store_true", help="Choose joint and continuous angle")
    p.add_argument("--multi", action="store_true", help="Hybrid PPO with attention curriculum")
    p.add_argument("--clearance", action="store_true", help="Phase 7 whole-arm features and levels 3-4")
    p.add_argument("--history", action="store_true", help="Phase 8 action history and stall costs")
    p.add_argument("--arc", action="store_true", help="Phase 9 directional contact-angle estimates")
    p.add_argument("--ik", action="store_true", help="Phase 11 IK-guided PPO at 1 mm")
    ablation = p.add_mutually_exclusive_group()
    ablation.add_argument("--ik-control", action="store_true", help="Matched PPO without IK guidance")
    ablation.add_argument("--ik-blind", action="store_true", help="IK commands without IK features")
    p.add_argument("--efficiency", action="store_true", help="Add motion and risk costs")
    p.add_argument("--init", type=Path, help="Start with policy weights and a fresh optimizer")
    p.add_argument("--device", choices=["auto", "cuda", "cpu"], default="auto")
    p.add_argument("--envs", type=int, default=8)
    p.add_argument("--rollout", type=int, default=256)
    p.add_argument("--updates", type=int, default=500)
    p.add_argument("--minibatch", type=int, default=512)
    p.add_argument("--epochs", type=int, default=5)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--gamma", type=float, default=.97)
    p.add_argument("--gae-lambda", type=float, default=.95)
    p.add_argument("--clip", type=float, default=.2)
    p.add_argument("--entropy", type=float, default=.015)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--output", type=Path)
    p.add_argument("--save-every", type=int, default=25)
    p.add_argument("--temperature", type=float, default=.35,
                   help="Only used at evaluation, not during PPO updates")
    args = p.parse_args(argv)
    if args.ik_control or args.ik_blind:
        args.ik = True
    if args.ik:
        if args.init:
            p.error("Phase 11 trains from scratch")
        args.arc = True
    if args.arc:
        args.history = True
    if args.history:
        args.clearance = True
    if args.clearance:
        args.multi = True
    if args.multi:
        args.hybrid = True
    if min(args.envs, args.rollout, args.updates, args.epochs, args.minibatch,
           args.save_every, args.lr) <= 0 or args.envs * args.rollout < 2:
        p.error("Positive parameters and at least two transitions per rollout required")
    if not (0 <= args.gamma <= 1 and 0 <= args.gae_lambda <= 1 and 0 < args.clip < 1
            and args.entropy >= 0 and args.temperature >= 0 and args.seed >= 0):
        p.error("Invalid hyperparameter")
    if args.output is None:
        prefix = "efficient-" if args.efficiency else ("hybrid-" if args.hybrid else "")
        if args.multi:
            prefix = "clearance-" if args.clearance else "multi-"
        if args.history:
            prefix = "history-"
        if args.arc:
            prefix = "arc-"
        if args.ik:
            prefix = "ik-control-" if args.ik_control else "ik-"
            if args.ik_blind:
                prefix = "ik-blind-"
        args.output = Path("runs/ppo") / (prefix +
                                          time.strftime("%Y%m%d-%H%M%S"))
    return args


def curriculum(iteration, updates, clearance=False):
    fraction = (iteration - 1) / updates
    if clearance:
        return 3 if fraction < .2 else 4
    return 1 if fraction < .1 else 2 if fraction < .4 else 3


def main(argv=None):
    args = parse_args(argv)
    # Delay torch imports so that Windows child processes only import the simulator.
    import torch
    from torch.utils.tensorboard import SummaryWriter
    from .env import ReachEnv
    from .ppo import ActorCritic, open_policy, save_checkpoint, update
    from .rollout import collect

    torch.set_num_threads(1)
    torch.manual_seed(args.seed)
    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    if device == "cuda" and not torch.cuda.is_available():
        raise RuntimeError("CUDA unavailable. Check torch build and NVIDIA driver.")
    hardware = torch.cuda.get_device_name() if device == "cuda" else "CPU"
    from .hybrid import HybridActorCritic
    from .attention import ArcActorCritic, AttentionActorCritic, ClearanceActorCritic, HistoryActorCritic
    network = HybridActorCritic if args.hybrid else ActorCritic
    if args.multi:
        network = ClearanceActorCritic if args.clearance else AttentionActorCritic
    if args.history:
        network = HistoryActorCritic
    if args.arc:
        network = ArcActorCritic
    if args.ik:
        from .ik_ppo import IKActorCritic
        network = IKActorCritic
    if args.init:
        _, initial, _ = open_policy(args.init)
        parents = {AttentionActorCritic: HybridActorCritic,
                   ClearanceActorCritic: AttentionActorCritic,
                   HistoryActorCritic: ClearanceActorCritic, ArcActorCritic: HistoryActorCritic}
        if type(initial.model) is parents.get(network):
            model = network(ReachEnv().arm.limits)
            model.transfer(initial.model)
            model.to(device)
        elif type(initial.model) is not network:
            raise ValueError("Checkpoint action space or architecture does not match the requested policy")
        else:
            model = initial.model.train().to(device)
    else:
        model = network(ReachEnv().arm.limits).to(device)
    costs = MotionCosts() if args.efficiency else None
    sampler = copy.deepcopy(model).cpu().eval() if device == "cuda" else model
    if args.ik:
        if args.ik_control:
            model.format = model.control_format
        if args.ik_blind:
            model.format = model.blind_format
        groups = model.parameters()
    elif args.arc:
        params = [p for n, p in model.named_parameters()
                  if not n.startswith("arc_head.") and n != "risk_gain"]
        groups = [dict(params=params),
                  dict(params=[*model.arc_head.parameters(), model.risk_gain], factor=6.)]
    elif args.history:
        params = [p for n, p in model.named_parameters() if not n.startswith("memory.")]
        groups = [dict(params=params), dict(params=model.memory.parameters(), factor=5.)]
    elif args.clearance:
        # The small residual head is new, while the backbone is typically fine-tuned.
        params = [p for n, p in model.named_parameters() if not n.startswith("adjust.")]
        groups = [dict(params=params), dict(params=model.adjust.parameters(), factor=3.)]
    else:
        groups = model.parameters()
    optimizer = torch.optim.Adam(groups, lr=args.lr, eps=1e-5)
    out = args.output
    out.mkdir(parents=True, exist_ok=False)
    config = dict(vars(args), device=device, hardware=hardware, torch=torch.__version__,
                  motion_costs=asdict(costs) if costs else None,
                  parameters=sum(p.numel() for p in model.parameters()))
    if args.history:
        from .history import WINDOW, PROGRESS_M, SMALL_DEG, REPEAT_COST, IDLE_COST
        config["history_settings"] = dict(window=WINDOW, progress_m=PROGRESS_M,
            small_deg=SMALL_DEG, repeat_cost=REPEAT_COST, idle_cost=IDLE_COST,
            head_lr_factor=1. if args.arc else 5.)
    if args.ik:
        from .ik import TOLERANCE, ATTEMPTS
        config["ik_settings"] = dict(tolerance=TOLERANCE, attempts=ATTEMPTS, level=4)
    elif args.arc:
        from .arc import HORIZON_DEG
        config["arc_settings"] = dict(horizon_deg=HORIZON_DEG, head_lr_factor=6.,
                                      initial_gain=model.risk_gain.item())
    (out / "config.json").write_text(json.dumps(config, default=str, indent=2), encoding="utf-8")
    print(f"Output {out} | {hardware} | {args.envs} simulators | "
          f"{config['parameters']} parameters", flush=True)
    envs = make_vector(args.envs, hybrid=args.hybrid, costs=costs, multi=args.multi,
                       clearance=args.clearance, history=args.history, arc=args.arc,
                       ik=args.ik, control=args.ik_control)
    try:
        level = 4 if args.ik else curriculum(1, args.updates, args.clearance)
        if args.multi:
            envs.call("set_level", level)
        obs, _ = envs.reset(seed=args.seed)
        with SummaryWriter(str(out / "tb"), flush_secs=10) as writer, (
            out / "history.jsonl").open("w", encoding="utf-8") as history:
            start = time.perf_counter()
            episodes = 0
            for i in range(1, args.updates + 1):
                target = 4 if args.ik else curriculum(i, args.updates, args.clearance)
                if args.multi and target != level:
                    level = target
                    envs.call("set_level", level)  # takes effect at the next reset
                lr = args.lr * (1 - .9 * (i - 1) / args.updates)
                for group in optimizer.param_groups:
                    group["lr"] = lr * group.get("factor", 1.)
                if sampler is not model:
                    sampler.load_state_dict(model.state_dict())
                obs, batch, stats = collect(envs, obs, sampler, args)
                losses = update(model, optimizer, [x.to(device) for x in batch], args)
                step = i * args.envs * args.rollout
                episodes += stats["episodes"]
                fps = int(step / (time.perf_counter() - start))
                row = dict(update=i, steps_total=step, episodes_total=episodes,
                           fps=fps, lr=lr, **stats, **losses)
                if args.multi:
                    row["curriculum"] = level
                for k, v in row.items():
                    group = "ppo" if k in losses else "episode" if k in stats else "run"
                    writer.add_scalar(f"{group}/{k}", v, step)
                history.write(json.dumps(row, allow_nan=False) + "\n")
                history.flush()
                if i == 1 or i % 10 == 0 or i == args.updates:
                    print(f"{i:4d}  steps={step}  fps={fps}  "
                          f"success={stats.get('success', 0):.1%}  "
                          f"collision={stats.get('collision', 0):.1%}  "
                          f"return={stats.get('episode_return', 0):.2f}", flush=True)
                if i % args.save_every == 0 or i == args.updates:
                    save_checkpoint(out / "policy.pt", model, step, args.seed, args.temperature)
                    writer.flush()
    finally:
        envs.close()
    export_curve(out / "history.jsonl", out / "training.svg")


if __name__ == "__main__":
    main()
