"""Phase 12.5 paired pilot. Both tasks use the same poses, scenes and IK restarts."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import mujoco as mj
import numpy as np

from .audit12 import Verifier, fingerprint, freeze, records, write_json
from .baselines import Budget, Exhausted, OFFSETS, detour
from .env import HOME
from .ik import IKSolver, TOLERANCE
from .scene import Scene, make_arm

ANGLE_DEG = 1.


def rotvec(goal, current):
    """World-frame shortest rotation, compatible with MuJoCo's angular Jacobian."""
    rotation = goal.reshape(3, 3) @ current.reshape(3, 3).T
    quat = np.empty(4)
    mj.mju_mat2Quat(quat, rotation.ravel())
    if quat[0] < 0:
        quat *= -1
    v = np.empty(3)
    mj.mju_quat2Vel(v, quat, 1.)
    return v


class PoseIK(IKSolver):
    def __init__(self, arm, rotation):
        super().__init__(arm)
        self.rotation = rotation

    def solve(self, guess):
        self._sync()
        m, d = self.arm.model, self.data
        bounds = m.jnt_range.T
        q = np.clip(np.deg2rad(guess), *bounds)
        jac = np.empty((6, 7))
        damping = np.eye(6)*.03**2
        for _ in range(81):
            d.qpos[:] = q
            self.arm.check_position(d)
            linear = self.arm.goal-d.site_xpos[self.site]
            angular = rotvec(self.rotation, d.site_xmat[self.site])
            if (np.linalg.norm(linear) <= TOLERANCE and
                    np.linalg.norm(angular) <= np.deg2rad(ANGLE_DEG)):
                return None if d.ncon else np.clip(np.rad2deg(q), *self.arm.limits.T)
            mj.mj_jacSite(m, d, jac[:3], jac[3:], self.site)
            jac[3:] *= .2
            error = np.concatenate((linear, .2*angular))
            dq = jac.T @ np.linalg.solve(jac @ jac.T+damping, error)
            q = np.clip(q+dq/max(1., np.max(np.abs(dq))/.22), *bounds)
        return None


def layouts(seed, count):
    scene = Scene(make_arm())
    scene.level = 4
    for s in range(seed, seed+count):
        rotation = scene.sample(np.random.default_rng(s), HOME, with_rotation=True)
        yield dict(seed=s, rotation=rotation.tolist(), scene=dict(
            angles=scene.initial, goal=scene.arm.goal.tolist(), obstacles=scene.objects))


def init():
    global scene, verifier
    scene = Scene(make_arm())
    scene.arm.model.opt.timestep = .001
    verifier = Verifier()


def trial(item, pose):
    layout = item["scene"]
    scene.place(layout["angles"], layout["goal"], layout["obstacles"])
    arm = scene.arm
    rotation = np.array(item["rotation"])
    solver = PoseIK(arm, rotation) if pose else IKSolver(arm)
    arm.meter = Budget()
    first = path = None
    for _, target in solver.candidates(np.random.default_rng(item["seed"])):
        if first is None:
            first = target
        path = solver.order(target)
        if path is not None:
            break
    row = dict(endpoints=arm.meter.endpoints, attempts=arm.meter.attempts, checks=arm.meter.checks,
               status="no_endpoint" if first is None else "order_failed")
    method = "direct"
    if path is None and first is not None:
        method = "detour"
        arm.meter = Budget(checks=100000)
        try:
            path = detour(solver, first)
        except Exhausted:
            row["status"] = "detour_budget"
        row["extra_checks"] = arm.meter.checks
    arm.meter = None
    if path is not None:
        audit = verifier.replay(layout, path)
        data = verifier.scene.arm.data
        angle = float(np.rad2deg(np.linalg.norm(rotvec(rotation, data.site_xmat[solver.site]))))
        ok = audit["success"] and (not pose or angle <= ANGLE_DEG)
        row.update(status=method if ok else "rejected", path=path, audit=audit, angle_deg=angle)
    return row


def paired(item):
    return dict(seed=item["seed"], position=trial(item, False), pose=trial(item, True))


def main():
    from collections import Counter
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, default=14000000)
    p.add_argument("--count", type=int, default=200)
    p.add_argument("--workers", type=int, default=6)
    p.add_argument("--output", type=Path, required=True)
    p.add_argument("--input", type=Path)
    args = p.parse_args()
    items = records(args.input) if args.input else list(layouts(args.seed, args.count))
    args.output.mkdir(parents=True, exist_ok=False)
    freeze(args.output/"poses.jsonl", items)
    with ProcessPoolExecutor(args.workers, initializer=init) as pool:
        rows = list(pool.map(paired, items))
    freeze(args.output/"episodes.jsonl", rows)
    stats = dict(count=len(rows), sha256=fingerprint(args.output/"poses.jsonl"),
                 angle_deg=ANGLE_DEG, planner_deg=.09, verifier_deg=.009, attempts=8,
                 detour_checks=100000, offsets_deg=OFFSETS)
    for key in ("position", "pose"):
        stats[key] = dict(Counter(r[key]["status"] for r in rows))
    stats["paired_direct"] = dict(Counter(
        f"{r['position']['status']=='direct'}_{r['pose']['status']=='direct'}" for r in rows))
    print(stats)
    write_json(args.output/"metrics.json", stats)


if __name__ == "__main__":
    main()
