"""Run one Phase 11 layout. The policy, IK planner and hybrid stack are separate modes."""
import argparse
import json
from pathlib import Path
from time import perf_counter

import numpy as np
import torch

from .beam import AdaptivePolicy
from .controller import Collision
from .env import ReachEnv
from .ik import ATTEMPTS, IKSolver, TOLERANCE, augment
from .ik_ppo import IKActorCritic
from .ppo import open_policy

ROOT = Path("examples/phase11")
STUDENT = Path("examples/phase10/student.pt")
MODES = ("fixed", "single", "multi", "control", "blind", "raw", "guard", "phase10", "refine", "combined")


def load_network(path, arm, expected):
    ckpt = torch.load(path, map_location="cpu", weights_only=True)
    net = IKActorCritic(arm.limits)
    if ckpt["format"] != expected or not torch.equal(net.limits, ckpt["model"]["limits"]):
        raise ValueError(f"Expected compatible {expected} weights")
    net.load_state_dict(ckpt["model"])
    net.format = expected
    return net.eval()


@torch.inference_mode()
def choose(env, model, obs, reference, rng, guard):
    """Sample from the trained distribution at evaluation temperature 0.35."""
    x = torch.from_numpy(augment(obs, env.arm.degrees, reference))
    logits, mean, scale, _ = model(x)
    scores = logits.numpy().astype(float)
    for _ in range(14):
        if not np.isfinite(scores).any():
            break
        p = np.exp((scores-scores.max())/.35)
        k = int(rng.choice(14, p=p/p.sum()))
        j = k % 7
        z = mean[j] if k < 7 else mean[j] + scale[j].exp() * (rng.normal()*np.sqrt(.35))
        u = model.bounded(x, torch.tensor(k), z)
        action = (j+1, u.reshape(1).numpy())
        if not guard or env.arm.can_execute(*env.command(action)):
            return action
        scores[k] = -np.inf
    return None


class Experiment:
    def __init__(self, modes, policy=ROOT/"policy.pt", control=ROOT/"control.pt",
                 blind=ROOT/"blind.pt", student=STUDENT):
        self.env = ReachEnv(hybrid=True, multi=True, clearance=True, history=True, arc=True)
        self.env.set_level(4)
        self.coarse = self.env.tolerance
        self.ik = IKSolver(self.env.arm)
        self.networks = {}
        for name, file, fmt in (("raw", policy, IKActorCritic.format),
                                ("blind", blind, IKActorCritic.blind_format),
                                ("control", control, IKActorCritic.control_format)):
            if name in modes or (name == "raw" and "guard" in modes):
                self.networks[name] = load_network(file, self.env.arm, fmt)
        if set(modes) & {"combined", "phase10", "refine"}:
            _, agent, self.temperature = open_policy(student)
            self.student = agent.model

    def layout(self, seed):
        self.env.reset(seed=seed)
        return dict(angles=self.env.scene.initial, goal=self.env.arm.goal.tolist(),
                    obstacles=self.env.scene.objects)

    def run(self, mode, seed, scene):
        if mode not in MODES:
            raise ValueError("Unknown Phase 11 mode")
        env = self.env
        arm = env.arm
        env.tolerance = TOLERANCE
        obs, _ = env.reset(seed=seed, options=scene)
        commands = []
        rotation = 0.
        collision = False
        rng = np.random.default_rng(seed)
        start = perf_counter()
        stage = mode
        candidate = None
        reference = None

        def execute(path):
            nonlocal rotation
            for joint, target in path:
                if len(commands) >= env.horizon:
                    raise RuntimeError("Exceeded command budget")
                before = arm.degrees[joint-1]
                arm.execute([(joint, target)])
                commands.append((joint, target))
                rotation += abs(target-before)

        def rollout(pick):
            nonlocal rotation, collision, obs
            while env.steps < env.horizon and env.distance > env.tolerance:
                action = pick()
                if action is None:
                    return
                before = arm.degrees
                obs, _, terminal, timeout, info = env.step(action)
                commands.append(info["command"])
                rotation += np.abs(arm.degrees-before).sum()
                collision = info["collision"]
                if terminal or timeout:
                    break

        if env.distance <= TOLERANCE:
            stage = "already_at_goal"
        elif mode in ("raw", "guard", "control", "blind"):
            if mode != "control":
                candidate, reference = next(self.ik.candidates(np.random.default_rng(seed)),
                                            (None, None))
            net = self.networks["raw" if mode == "guard" else mode]
            rollout(lambda: choose(env, net, obs, reference, rng, mode == "guard"))
        else:
            path = None
            if mode in ("fixed", "single", "multi", "combined"):
                attempts = 1 if mode in ("fixed", "single") else ATTEMPTS
                path, candidate = self.ik.plan(seed, env.horizon, attempts, fixed=mode == "fixed")
            if path is not None:
                stage = "direct"
                execute(path)
            elif mode in ("combined", "phase10", "refine"):
                env.tolerance = self.coarse
                agent = AdaptivePolicy(env, self.student)
                rollout(lambda: agent.choose(rng, None, self.temperature, True)[0])
                stage = "coarse"
                if mode != "phase10" and not collision and TOLERANCE < env.distance <= self.coarse:
                    path, candidate = self.ik.plan(seed, env.horizon-len(commands), spread=4.)
                    stage = "refine" if path is not None else "refine_failed"
                    if path is not None:
                        execute(path)
            else:
                stage = "no_plan"

        elapsed = (perf_counter()-start)*1000
        distance = float(np.linalg.norm(arm.tcp-arm.goal))
        return dict(seed=seed, mode=mode, stage=stage, candidate=candidate,
                    success=not collision and distance <= TOLERANCE,
                    within_40mm=not collision and distance <= self.coarse,
                    collision=collision, distance_mm=distance*1000,
                    steps=len(commands), commands=commands, rotation_deg=float(rotation),
                    time_s=arm.data.time, wall_ms=elapsed,
                    ik_reference=None if reference is None else reference.tolist())


def main():
    from .demo import playback, snapshot
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=MODES, default="combined")
    p.add_argument("--policy", type=Path, default=ROOT/"policy.pt")
    p.add_argument("--control", type=Path, default=ROOT/"control.pt")
    p.add_argument("--blind", type=Path, default=ROOT/"blind.pt")
    p.add_argument("--seed", type=int, default=11000000)
    p.add_argument("--scene", type=Path)
    p.add_argument("--snapshot", type=Path)
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    torch.set_num_threads(1)
    runner = Experiment([args.mode], args.policy, args.control, args.blind)
    scene = (json.loads(args.scene.read_text(encoding="utf-8")) if args.scene
             else runner.layout(args.seed))
    result = runner.run(args.mode, args.seed, scene)
    print(json.dumps(result, indent=2, allow_nan=False), flush=True)
    if args.view or args.snapshot:
        env = runner.env
        env.reset(seed=args.seed, options=scene)
        trace = [env.arm.tcp]
        with playback(env.arm, args.view) as frame:
            def capture(joint, data):
                trace.append(env.arm.tcp)
                if frame:
                    frame(joint, data)
            try:
                env.arm.execute(result["commands"], capture)
            except Collision:
                if not result["collision"]:
                    raise
            if args.snapshot:
                args.snapshot.parent.mkdir(parents=True, exist_ok=True)
                snapshot(env.arm, trace, args.snapshot, 195.)


if __name__ == "__main__":
    main()
