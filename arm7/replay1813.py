"""Replay a verified plan on a simulated clock or audit all saved path profiles."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from dataclasses import asdict
import json
from math import isclose
from pathlib import Path

import numpy as np

from .audit12 import freeze
from .phase1812 import verify_path
from .phase1813 import DATA, DEFAULT, WORKERS, jobs, placed, solve
from .report1813 import fastest, read, shortest
from .timing1813 import Profile, execute


def check_clock(arm, plan, profile, frame=None):
    target = arm.degrees
    for j, angle in plan["path"]:
        target[j-1] = angle
    duration = execute(arm, plan["path"], profile, frame)
    error = float(np.linalg.norm(arm.tcp-arm.goal)*1000)
    if (not isclose(duration, plan["total_s"], abs_tol=1e-8, rel_tol=0.) or error > 1.
            or not np.allclose(arm.degrees, target, atol=1e-8, rtol=0.)
            or arm.data.qvel.any() or abs(error-plan["error_mm"]) > 1e-7):
        raise ValueError("Timed replay disagrees with the planned execution")
    return dict(simulated_s=duration, error_mm=error)


def audit(pair):
    r, (_, item, *_) = pair
    scene = item["scene"]
    arm = placed(item["robot"], scene)
    checks = {}
    for p in r["initial"]+r["frontier"]:
        path = tuple(map(tuple, p["path"]))
        if path not in checks:
            arm.reset(goal=scene["goal"])
            checks[path] = dict(source=p["source"], **check_clock(arm, p, DEFAULT))
    if len(checks) != r["verified"]:
        raise ValueError("Missing timed replays")
    return dict(seed=r["seed"], checks=list(checks.values()))


def replay(job, row, profile, at, view=False):
    item = job[1]
    plans = row["frontier"]
    if not plans:
        raise ValueError("No verified path for this scene")
    if at == "previous":
        plan = next((p for p in row["initial"] if p["source"] == "previous"), None)
        if plan is None:
            raise ValueError("No previous path")
    else:
        plan = (fastest if at == "time" else shortest)(plans)
    arm = placed(item["robot"], item["scene"])
    verify_path(item, arm, plan["path"])
    print(json.dumps(dict(seed=row["seed"], robot=row["robot"], profile=asdict(profile),
                          envelope=row["envelope"], options=[{k: p[k] for k in (
                              "commands", "motion_s", "total_s", "rotation_deg")} for p in plans],
                          selected=plan), indent=2, allow_nan=False), flush=True)
    if not view:
        return check_clock(arm, plan, profile)
    from .demo import playback
    for g, body in enumerate(arm.model.geom_bodyid):
        arm.model.geom_group[g] = 0
        if arm.model.body(body).name.startswith("obstacle"):
            arm.model.geom_rgba[g] = (.95, .26, .14, .8)
        elif body:
            arm.model.geom_rgba[g] = (.35, .64, .85, 1.) if body % 2 else (.82, .9, .95, 1.)
    with playback(arm, True, mark_goal=True) as frame:
        return check_clock(arm, plan, profile, frame)


def limits(value):
    values = tuple(map(float, value.split(",")))
    return values[0] if len(values) == 1 else values


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--audit", type=Path, help="New JSONL for default profile on the full archive")
    p.add_argument("--at", choices=("time", "count", "previous"), default="time")
    p.add_argument("--speed", type=limits, default=DEFAULT.speed, help="deg/s, scalar or comma list")
    p.add_argument("--acceleration", type=limits, default=DEFAULT.acceleration, help="deg/s^2")
    p.add_argument("--delay-ms", type=float, default=1000*DEFAULT.delay)
    p.add_argument("--input", type=Path, default=DATA, help="Directory with Phase 18.13 logs")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    profile = Profile(args.speed, args.acceleration, args.delay_ms/1000)
    if args.audit:
        if profile != DEFAULT or args.view or args.audit.exists() or args.at != "time":
            p.error("Use --audit with a new output path and default profile")
        with ProcessPoolExecutor(max_workers=WORKERS) as pool:
            freeze(args.audit, list(pool.map(audit, zip(read(args.input), jobs(), strict=True))))
    else:
        if args.input != DATA and profile != DEFAULT:
            p.error("Custom profiles rerun the search from the development scenes. Omit --input.")
        job = next((j for j in jobs() if j[1]["seed"] == args.seed), None)
        if not job:
            p.error("Unknown development seed")
        try:
            # A different speed profile changes dominance. Rebuild the portfolio.
            row = (solve(job, profile) if profile != DEFAULT else
                   next(r for r in read(args.input) if r["seed"] == args.seed))
            print(json.dumps(replay(job, row, profile, args.at, args.view)))
        except ValueError as exc:
            p.error(str(exc))
