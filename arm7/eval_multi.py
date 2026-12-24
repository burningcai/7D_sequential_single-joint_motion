"""Compare transfer and multi-obstacle policies on identical, seeded scenes."""
import argparse
import json
from pathlib import Path

import mujoco as mj
import numpy as np
import torch

from .arc import ARC_DIM, HORIZON_DEG
from .attention import ArcActorCritic, AttentionActorCritic, ClearanceActorCritic, HistoryActorCritic
from .compare import metrics, paired_metrics
from .hybrid import HybridActorCritic, HybridPolicy
from .policy import episode
from .ppo import open_policy
from .scene import GAP_LIMIT, LINK_OBS_DIM, OBS_DIM
from .train import save


class NearestCenter(torch.nn.Module):
    """Adapter for the frozen 16-input policy. The controller still sees all objects."""
    def __init__(self, old):
        super().__init__()
        self.old = old

    def forward(self, obs):
        tokens = obs[13:].reshape(-1, 10)
        d = (tokens[:, :3] - obs[7:10]).norm(dim=-1)
        nearest = d.masked_fill(tokens[:, 9] == 0, torch.inf).argmin()
        return self.old(torch.cat((obs[:13], tokens[nearest, :3])))

    def bounded(self, obs, joint, z):
        return self.old.bounded(obs, joint, z)


class WithoutNewInputs(torch.nn.Module):
    """Inference-only sensitivity check. Mask only the newest observation channels."""
    def __init__(self, model):
        super().__init__()
        self.model = model

    def forward(self, obs):
        x = obs.clone()
        if isinstance(self.model, ArcActorCritic):
            x[..., -ARC_DIM:] = HORIZON_DEG
        elif isinstance(self.model, HistoryActorCritic):
            x[..., LINK_OBS_DIM:] = 0.
        else:
            x[..., OBS_DIM:-14] = GAP_LIMIT
            x[..., -14:] = 0.
        return self.model(x)

    def bounded(self, obs, joint, z):
        return self.model.bounded(obs, joint, z)


def paired_change(before, after, key):
    """Paired bootstrap of the rate difference, resampling whole scenes."""
    changes = np.array([int(b[key]) - int(a[key]) for a, b in zip(before, after, strict=True)])
    counts = np.bincount(changes + 1, minlength=3)
    n = len(changes)
    sample = np.random.default_rng(42).multinomial(n, counts / n, size=10000)
    ci = np.quantile((sample[:, 2] - sample[:, 0]) / n, [.025, .975])
    return dict(delta=float(changes.mean()), ci95=ci.tolist(),
                before_only=int(counts[0]), after_only=int(counts[2]))


def timeout_flags(row):
    timeout = not (row["success"] or row["collision"] or row["blocked"])
    last = row["commands"][-8:]
    return dict(timeout=timeout, repeated_timeout=timeout and len(last) == 8
                and len({joint for joint, _ in last}) == 1)


def contact_summary(env, row):
    """Classify attempts after execution. The probe cannot influence the action."""
    commands = row["commands"]
    switches = sum(a[0] != b[0] for a, b in zip(commands, commands[1:]))
    counts = dict(first=int(bool(commands)), switch=switches,
                  repeat=max(0, len(commands)-1-switches))
    kind, endpoint_free = None, None
    if row["collision"]:
        joint, target = commands[-1]
        kind = ("first" if len(commands) == 1 else
                "repeat" if joint == commands[-2][0] else "switch")
        arm = env.arm
        probe = mj.MjData(arm.model)
        probe.mocap_pos[:] = arm.data.mocap_pos
        probe.qpos[:] = arm.data.qpos
        probe.qpos[joint - 1] = np.deg2rad(target)
        mj.mj_fwdPosition(arm.model, probe)
        endpoint_free = probe.ncon == 0
    return dict(attempts=counts, collision_kind=kind, collision_with_free_endpoint=endpoint_free)


def contact_rates(records):
    rates = {}
    for kind in ("first", "switch", "repeat"):
        count = sum(r["attempts"][kind] for r in records)
        hits = sum(r["collision_kind"] == kind for r in records)
        rates[kind] = dict(commands=count, collisions=hits, rate=hits/count if count else None)
    rates["free_endpoints"] = sum(r["collision_with_free_endpoint"] is True for r in records)
    return rates


def benchmark(path, baseline, output, seed, count, *, level_only=None, raw_only=False):
    torch.set_num_threads(1)
    env, policy, temperature = open_policy(path)
    old_env, old, _ = open_policy(baseline)
    if type(policy.model) is ArcActorCritic and type(old.model) is HistoryActorCritic:
        agents = dict(history=(old_env, old.model), arc=(env, policy.model))
    elif type(policy.model) is HistoryActorCritic and type(old.model) is ClearanceActorCritic:
        agents = dict(clearance=(old_env, old.model), history=(env, policy.model))
    elif type(policy.model) is ClearanceActorCritic and type(old.model) is AttentionActorCritic:
        agents = dict(attention=(old_env, old.model), clearance=(env, policy.model))
    elif type(policy.model) is AttentionActorCritic and type(old.model) is HybridActorCritic:
        agents = dict(nearest=(env, NearestCenter(old.model)), attention=(env, policy.model))
    else:
        raise ValueError("Compare Phase 9 with 8, Phase 8 with 7, Phase 7 with 6 or Phase 6 with 5.1")
    output.mkdir(exist_ok=True, parents=True)
    report = dict(seed=seed, count_per_level=count, policy=str(path), baseline=str(baseline),
                  temperature=temperature, levels={})
    with (output / "episodes.jsonl").open("w", encoding="utf-8") as log:
        for level in ((level_only,) if level_only else (1, 2, 3, 4)):
            env.set_level(level)
            start = seed if level_only else seed + (level - 1) * count
            # Generate once and replay the exact poses, dimensions and shape list.
            scenes = []
            for s in range(start, start + count):
                env.reset(seed=s)
                scenes.append(dict(angles=env.scene.initial, goal=env.arm.goal.tolist(),
                                   obstacles=env.scene.objects))
            result = dict(first_seed=start)
            report["levels"][str(level)] = result
            for mode in (("raw",) if raw_only else ("raw", "guard", "recovery")):
                matched = []
                comparisons = agents.copy()
                if env.clearance and mode == "raw":
                    comparisons["ablated"] = (env, WithoutNewInputs(policy.model))
                for label, (sim, model) in comparisons.items():
                    sim.set_level(level)
                    agent = HybridPolicy(sim, model, recover=mode == "recovery")
                    records = []
                    for s, scene in enumerate(scenes, start):
                        row, _ = episode(sim, agent, s, np.random.default_rng(s), temperature,
                                         options=scene, guard=mode != "raw")
                        row.update(timeout_flags(row))
                        row.update(contact_summary(sim, row))
                        records.append(row)
                        log.write(json.dumps(dict(level=level, agent=label, mode=mode, **row),
                                             allow_nan=False) + "\n")
                    m = metrics(records)
                    m["contacts"] = contact_rates(records)
                    m["repeated_timeouts"] = sum(r["repeated_timeout"] for r in records)
                    m["by_count"] = {str(n): metrics([r for r in records if r["obstacle_count"] == n])
                                     for n in sorted({r["obstacle_count"] for r in records})}
                    result[f"{label}_{mode}"] = m
                    matched.append(records)
                    print(f"L{level} {label:10} {mode:8} success {m['successes']}/{count} "
                          f"collision {m['collisions']} timeout {m['timeouts']} "
                          f"blocked {m['blocked']}", flush=True)
                result["paired_" + mode] = paired_metrics(*matched[:2], names=tuple(agents))
                for key in ("success", "collision", "timeout", "repeated_timeout"):
                    result["paired_" + mode][key] = paired_change(*matched[:2], key)
                    if len(matched) == 3:
                        result["paired_" + mode]["vs_ablated_" + key] = paired_change(
                            matched[2], matched[1], key)
            save(output / "metrics.json", report)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--policy", type=Path, default=Path("examples/phase6/policy.pt"))
    parser.add_argument("--baseline", type=Path, default=Path("examples/phase51/policy.pt"))
    parser.add_argument("--output", type=Path, default=Path("runs/ppo/multi_eval"))
    parser.add_argument("--seed", type=int, default=6000000)
    parser.add_argument("--count", type=int, default=100, help="Scenarios per level")
    parser.add_argument("--level", type=int, choices=range(1, 5), help="Use one level starting at --seed")
    parser.add_argument("--raw-only", action="store_true", help="Skip guard and recovery")
    args = parser.parse_args()
    if args.seed < 0 or args.count < 1:
        parser.error("Use a nonnegative seed and positive count")
    benchmark(args.policy, args.baseline, args.output, args.seed, args.count,
              level_only=args.level, raw_only=args.raw_only)


if __name__ == "__main__":
    main()
