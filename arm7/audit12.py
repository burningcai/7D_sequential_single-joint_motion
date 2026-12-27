"""Independent, angle-driven validation of sequential commands on a separate MuJoCo model."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
import math
from numbers import Integral
from pathlib import Path

import mujoco as mj
import numpy as np

from .scene import Scene, make_arm

DATA = Path("examples/phase12")
DEV = DATA/"dev.jsonl"


def write_json(path, data):
    path.write_text(json.dumps(data, indent=2, allow_nan=False)+"\n", encoding="utf8", newline="\n")


def records(path):
    with path.open(encoding="utf8") as stream:
        return [json.loads(line) for line in stream]


def fingerprint(path):
    return hashlib.sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


def freeze(path, rows):
    if not rows or len({r["seed"] for r in rows}) != len(rows):
        raise ValueError("Expected unique, nonempty scene list")
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("x", encoding="utf8", newline="\n") as out:
        for row in rows:
            out.write(json.dumps(row, allow_nan=False, separators=(",", ":"))+"\n")


def extract(root):
    for split, start in (("retest", 11000000), ("holdout", 12000000)):
        rows = records(root/split/"episodes.jsonl")
        if [r["seed"] for r in rows] != list(range(start, start+400)):
            raise ValueError("Unexpected Phase 11 cohort")
        for r in rows:
            result = r["results"]["combined"]
            yield dict(seed=r["seed"], scene=r["scene"], commands=result["commands"],
                       old_success=result["success"], multi8=r["results"]["multi"]["success"])


class Verifier:
    def __init__(self, scene=None):
        self.scene = Scene(make_arm()) if scene is None else scene

    def replay(self, layout, commands, step=.009, clearance=True):
        """Stop at the first sampled contact. No calls to Arm.execute or planner samplers."""
        if not math.isfinite(step) or step <= 0 or len(commands) > 32:
            raise ValueError("Invalid angular interval or command count")
        scene = self.scene
        scene.place(layout["angles"], layout["goal"], layout["obstacles"])
        arm = scene.arm
        model, d = arm.model, arm.data
        q = np.asarray(layout["angles"], dtype=float).copy()
        rotation = elapsed = 0.
        switches = 0
        previous = None
        samples = 1
        hit = None

        def gap():
            return min(mj.mj_geomDistance(model, d, a, b, 10., None)
                       for a in scene.links for b in scene.active)

        minimum = gap() if clearance else None
        for i, (joint, target) in enumerate(commands, 1):
            if isinstance(joint, bool) or not isinstance(joint, Integral) or not 1 <= joint <= model.nq:
                raise ValueError(f"Expected a joint number from 1 to {model.nq}")
            j = joint-1
            lo, hi = arm.limits[j]
            if not lo <= target <= hi:
                raise ValueError("Joint angle outside limits")
            delta = target-q[j]
            if delta == 0:
                continue
            switches += int(previous is not None and previous != joint)
            previous = joint
            count = math.ceil(abs(delta)/step)
            stride = max(1, int(.9/step))
            for k in range(1, count+1):
                angle = target if k == count else q[j]+delta*k/count
                d.qpos[j] = math.radians(angle)
                mj.mj_fwdPosition(model, d)
                samples += 1
                if clearance and (k % stride == 0 or k == count or d.ncon):
                    minimum = min(minimum, gap())
                if d.ncon:
                    pair = d.contact[0]
                    hit = dict(command=i, joint=int(joint), angle_deg=float(angle),
                               pair=[model.geom(g).name for g in pair.geom],
                               depth_mm=float(-pair.dist*1000))
                    break
            rotation += abs(delta)*k/count
            elapsed += math.ceil(abs(delta)*k/count/.9)*.01
            if hit:
                break
            q[j] = target
        error = float(np.linalg.norm(arm.tcp-arm.goal)*1000)
        return dict(success=hit is None and error <= 1., hit=hit, error_mm=error,
                    samples=samples, commands=len(commands), switches=switches,
                    rotation_deg=float(rotation), motion_s=round(elapsed, 8),
                    clearance_mm=None if minimum is None else minimum*1000)


def init():
    global checker
    checker = Verifier()


def audit(row):
    return dict(seed=row["seed"], old_success=row["old_success"], **{
        str(step): checker.replay(row["scene"], row["commands"], step, clearance=step == .009)
        for step in (.9, .09, .009)})


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--extract", type=Path, help="Export original Phase 11 logs once")
    p.add_argument("--input", type=Path, default=DEV)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int, help="Print one trace without writing results")
    p.add_argument("--workers", type=int, default=6)
    args = p.parse_args()
    if args.workers < 1 or (args.extract and args.seed is not None):
        p.error("Use positive workers and --output when extracting historical data")
    if args.extract:
        freeze(args.input, list(extract(args.extract)))
    rows = records(args.input)
    if args.seed is not None:
        row = next((r for r in rows if r["seed"] == args.seed), None)
        if row is None:
            p.error("Unknown seed")
        init()
        print(json.dumps(audit(row), indent=2))
        return
    args.output.mkdir(parents=True, exist_ok=False)
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        results = list(pool.map(audit, rows, chunksize=4))
    freeze(args.output/"replays.jsonl", results)
    report = dict(sha256=fingerprint(args.input), count=len(rows), mujoco=mj.__version__,
                  mismatch=[r["seed"] for r in results if r["old_success"] != r["0.9"]["success"]])
    for step in (".9", ".09", ".009"):
        key = "0"+step
        hits = {r["seed"]: r[key]["hit"] for r in results if r[key]["hit"]}
        report[key] = dict(success=sum(r[key]["success"] for r in results), hits=hits)
        print(key, report[key]["success"], "hits", list(hits), flush=True)
    write_json(args.output/"audit.json", report)


if __name__ == "__main__":
    main()
