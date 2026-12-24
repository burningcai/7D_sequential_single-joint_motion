"""Replay the Phase 9 failure cohort and measure late progress and contact geometry."""
import argparse
import json
from collections import Counter
from pathlib import Path

import mujoco as mj
import numpy as np

from .arc import HORIZON_DEG
from .env import ReachEnv

LOG = Path("runs/ppo/phase9/holdout/episodes.jsonl")
COHORT = Path("examples/phase10/failures.jsonl")


def collision_detail(env, joint, target):
    arm = env.arm
    start, end, count = arm._segment(joint, target)
    predicted = env.arc.observe()[joint - 1 + 7 * int(end < start)]
    probe = mj.MjData(arm.model)
    probe.mocap_pos[:] = arm.data.mocap_pos
    probe.qpos[:] = arm.data.qpos
    for angle in arm._samples(start, end, count):
        probe.qpos[joint-1] = angle
        mj.mj_fwdPosition(arm.model, probe)
        if probe.ncon:
            pair = [arm.model.geom(i).name for i in probe.contact[0].geom]
            break
    else:
        raise ValueError("Logged collision did not reproduce")
    probe.qpos[joint-1] = end
    mj.mj_fwdPosition(arm.model, probe)
    travel = abs(np.rad2deg(end-start))
    return dict(joint=joint, pair=pair, target_free=probe.ncon == 0, travel_deg=float(travel),
                hit_deg=float(abs(np.rad2deg(angle-start))), estimate_deg=float(predicted),
                warned=bool(predicted < HORIZON_DEG and predicted <= travel))


def diagnose(env, record):
    scene = {key: record[key] for key in ("angles", "goal", "obstacles")}
    env.reset(options=scene)
    distances = [env.distance]
    detail = None
    commands = record["commands"]
    for i, (j, target) in enumerate(commands):
        if record["collision"] and i == len(commands)-1:
            detail = collision_detail(env, j, target)
            break
        env.arm.execute([(j, target)])
        distances.append(float(np.linalg.norm(env.arm.tcp-env.arm.goal)))
    if detail:
        category = "warned" if detail["warned"] else "unpredicted"
    else:
        if len(commands) != env.horizon or abs(record["distance"]-distances[-1]) > 1e-6:
            raise ValueError("Logged timeout did not reproduce")
        gain = distances[-9] - min(distances[-8:])
        category = "plateau" if gain < .005 else "late_progress"
    return dict(seed=record["seed"], **scene, commands=commands, cause=category,
                contact=detail, distances_m=distances)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--log", type=Path, default=LOG)
    p.add_argument("--output", type=Path, default=COHORT)
    args = p.parse_args()
    env = ReachEnv(hybrid=True, multi=True, clearance=True, history=True, arc=True)
    rows = [r for r in map(json.loads, args.log.read_text(encoding="utf-8").splitlines())
            if r["level"] == 4 and r["agent"] == "arc" and r["mode"] == "raw"]
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        p.error("Expected one Phase 9 raw record per seed")
    failures = [diagnose(env, r) for r in rows if not r["success"]]
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text("".join(json.dumps(r, allow_nan=False)+"\n" for r in failures),
                           encoding="utf-8")
    print(len(rows), "episodes", Counter(r["cause"] for r in failures))
    print("Contacts:", Counter(tuple(r["contact"]["pair"]) for r in failures if r["contact"]))


if __name__ == "__main__":
    main()
