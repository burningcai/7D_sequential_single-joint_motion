"""Replay an ordered queue or run a policy, optionally in the MuJoCo viewer."""
import argparse
import json
import time
from contextlib import contextmanager
from pathlib import Path

import numpy as np

from .controller import Arm, Collision
from .env import ReachEnv
from .policy import episode
from .train import load_policy


def snapshot(arm, trace, path, azimuth):
    """Render actual tool samples and the final pose with the MuJoCo camera."""
    import mujoco as mj
    from PIL import Image
    camera = mj.MjvCamera()
    mj.mjv_defaultCamera(camera)
    camera.lookat[:] = [.4, 0., .48]
    camera.azimuth, camera.elevation, camera.distance = azimuth, -22., 1.85
    with mj.Renderer(arm.model, height=700, width=1180) as renderer:
        renderer.update_scene(arm.data, camera=camera)
        scene = renderer.scene
        for i, point in enumerate(trace):
            if scene.ngeom == scene.maxgeom:
                break
            dot = scene.geoms[scene.ngeom]
            scene.ngeom += 1
            mj.mjv_initGeom(dot, mj.mjtGeom.mjGEOM_SPHERE, np.full(3, .005 if i else .016),
                           point, np.eye(3).ravel(), np.array([1., .65, .03, 1.], np.float32))
            dot.emission = .6
        Image.fromarray(renderer.render()).save(path)


@contextmanager
def playback(arm, show, *, mark_goal=False):
    if not show:
        yield None
        return
    import mujoco.viewer
    with mujoco.viewer.launch_passive(arm.model, arm.data) as viewer:
        if arm.goal[2] > 0:
            viewer.cam.azimuth = 195 if arm.goal[1] < 0 else 165
            viewer.cam.lookat[1] = arm.goal[1] / 3
            viewer.cam.distance = 1.85
        trace = viewer.user_scn
        color = np.array([1., .68, .05, 1.], dtype=np.float32)
        rotation = np.eye(3).flatten()
        if mark_goal:
            with viewer.lock():
                viewer.cam.lookat[:] = .5*(arm.tcp+arm.goal)
                viewer.cam.distance = 2.
                marker = trace.geoms[trace.ngeom]
                trace.ngeom += 1
                mujoco.mjv_initGeom(marker, mujoco.mjtGeom.mjGEOM_SPHERE,
                                   np.full(3, .025), arm.goal, rotation,
                                   np.array([.14, .94, .53, .65], dtype=np.float32))
        viewer.sync()

        def frame(joint, data):
            if not viewer.is_running():
                raise KeyboardInterrupt
            with viewer.lock():
                if trace.ngeom < trace.maxgeom:
                    point = trace.geoms[trace.ngeom]
                    trace.ngeom += 1
                    mujoco.mjv_initGeom(point, mujoco.mjtGeom.mjGEOM_SPHERE,
                                       np.full(3, .005), arm.tcp, rotation, color)
                    point.emission = .55
            viewer.sync()
            time.sleep(arm.model.opt.timestep)
        yield frame
        while viewer.is_running():
            viewer.sync()
            time.sleep(.05)


def parse_command(token):
    try:
        joint, angle = token.split(":")
        return int(joint), float(angle)
    except ValueError as error:
        raise argparse.ArgumentTypeError("Use JOINT:DEGREES, e.g. 3:-10") from error


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--commands", nargs="+", type=parse_command)
    mode.add_argument("--policy", help="Path to linear policy.json or PPO policy.pt")
    parser.add_argument("--no-guard", action="store_true", help="Disable policy pre-check")
    parser.add_argument("--recover", action="store_true", help="Enable geometric stall recovery")
    search = parser.add_mutually_exclusive_group()
    search.add_argument("--beam", type=int, choices=range(1, 6), help="Checked queue search depth")
    search.add_argument("--adaptive", action="store_true", help="Switch to depth 3 when needed")
    parser.add_argument("--width", type=int, default=8, help="Search beam width")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--goal", type=float, nargs=3)
    parser.add_argument("--obstacle", type=float, nargs=3)
    parser.add_argument("--level", type=int, choices=[1, 2, 3, 4], help="Multi-scene difficulty")
    parser.add_argument("--scene", type=Path, help="Multi-scene JSON: angles, goal and obstacles")
    parser.add_argument("--snapshot", type=Path, help="Save a MuJoCo trajectory PNG")
    parser.add_argument("--clearance-plot", type=Path, help="Save per-link clearance SVG")
    parser.add_argument("--azimuth", type=float, default=205., help="Snapshot camera angle")
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    if (args.beam or args.adaptive) and (not args.policy or args.no_guard or args.recover or args.width < 1):
        parser.error("Search requires a policy, positive width and pre-checks without --recover")
    if not args.beam and args.width != 8:
        parser.error("--width requires --beam")
    if args.recover and (not args.policy or args.no_guard):
        parser.error("--recover requires a hybrid policy and collision pre-checks")
    if (args.snapshot or args.clearance_plot) and not args.policy:
        parser.error("Plotting requires --policy")
    if (args.level or args.scene) and (not args.policy or args.goal or args.obstacle
                                      or (args.level and args.scene)):
        parser.error("Use --level or --scene alone with a multi-obstacle model")
    try:
        if args.policy:
            if (args.goal is None) != (args.obstacle is None):
                parser.error("Provide both --goal and --obstacle")
            options = dict(goal=args.goal, obstacle=args.obstacle) if args.goal else None
            if args.policy.endswith(".pt"):
                import torch
                from .ppo import open_policy
                torch.set_num_threads(1)
                env, policy, temperature = open_policy(args.policy)
            else:
                env = ReachEnv()
                policy, temperature = load_policy(env, args.policy), .35
            if env.scene:
                if args.level:
                    env.set_level(args.level)
                if args.scene:
                    options = json.loads(args.scene.read_text(encoding="utf-8-sig"))
                    if not isinstance(options, dict) or not {"goal", "obstacles"} <= options.keys():
                        parser.error("Scene requires goal and obstacles")
                elif options:
                    options = dict(goal=args.goal, obstacles=[
                        dict(kind="sphere", center=args.obstacle, size=[.085])])
            elif args.level or args.scene or args.clearance_plot:
                parser.error("--level, --scene and --clearance-plot require a multi-obstacle model")
            if args.beam or args.adaptive:
                if not env.arc:
                    parser.error("Search requires a Phase 9 compatible policy")
                from .beam import AdaptivePolicy, BeamPolicy
                policy = (AdaptivePolicy(env, policy.model) if args.adaptive else
                          BeamPolicy(env, policy.model, args.beam, args.width))
            if args.recover:
                if not env.hybrid:
                    parser.error("--recover requires a hybrid model")
                from .hybrid import HybridPolicy
                policy = HybridPolicy(env, policy.model, recover=True)
            env.reset(seed=args.seed, options=options)
            with playback(env.arm, args.view) as show_frame:
                if args.clearance_plot:
                    from .clearance_plot import ClearancePlot
                    plot = ClearancePlot(env)
                if args.snapshot or args.clearance_plot:
                    trace = [env.arm.tcp]
                    def capture(joint, data):
                        if args.snapshot:
                            trace.append(env.arm.tcp)
                        if args.clearance_plot:
                            plot.record(joint)
                        if show_frame:
                            show_frame(joint, data)
                    env.on_frame = capture
                else:
                    env.on_frame = show_frame
                result, _ = episode(env, policy, args.seed, np.random.default_rng(args.seed),
                                    temperature=temperature, options=options,
                                    guard=not args.no_guard)
                if args.snapshot:
                    snapshot(env.arm, trace, args.snapshot, args.azimuth)
                if args.clearance_plot:
                    result["closest_sample"] = plot.save(args.clearance_plot, result)
                if args.beam or args.adaptive:
                    result.update(depth=policy.depth, width=policy.width, expanded=policy.expanded,
                                  search_ms=[1000*t for t in policy.times])
                    if args.adaptive:
                        result["switched_at"] = policy.switched_at
                print(json.dumps(result, indent=2))
        else:
            if args.goal:
                parser.error("--goal requires --policy")
            arm = Arm()
            if args.obstacle:
                arm.reset(obstacle=args.obstacle)
            queue = args.commands or [(1, 90), (3, 10), (2, 100)]
            print("Queue (joint, absolute degrees):", queue)
            with playback(arm, args.view) as frame:
                arm.execute(queue, frame)
                print("Final angles (deg):", arm.degrees.round(5))
                print("TCP (m):", arm.tcp.round(5))
    except KeyboardInterrupt:
        return
    except (OSError, ValueError, KeyError, Collision) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
