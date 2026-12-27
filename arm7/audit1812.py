"""Recompute exclusions with MuJoCo FK and explicit command permutations."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import permutations
from pathlib import Path
import json

import mujoco as mj
import numpy as np

from .audit12 import fingerprint, freeze, records
from .phase1812 import DATA, WORKERS, NativeArc, solve, tasks, signature
from .triples1812 import Orders, TOLERANCE, PAD, obstructed


class CrossCheck:
    """Independent center kinematics and order traversal; shared contact primitives."""

    def __init__(self, arm):
        self.arm = arm
        self.arc = NativeArc(arm)
        self.data = mj.MjData(arm.model)
        self.data.mocap_pos[:] = arm.data.mocap_pos
        self.data.mocap_quat[:] = arm.data.mocap_quat
        self.jac = np.empty((3, arm.model.nv))
        self.tcp = arm.model.site("tcp").id
        self.counts = dict(positions=0, contacts=0, blocked=0, permutations=0)

    def positions(self, axes, boxes):
        # Rebuild each pruned cell's center and derivatives without Rodrigues
        # composition. Recheck that the error bound still exceeds tolerance.
        m, d = self.arm.model, self.data
        n, k = axes.shape
        centers = np.deg2rad(boxes.mean(axis=2))
        h = np.deg2rad(np.diff(boxes, axis=2)[:, :, 0])*.5
        J = np.empty((n, 3, k))
        gap = np.empty((n, 3))
        target = self.arm.goal
        for row, ids in enumerate(axes):
            d.qpos[:] = self.arm.data.qpos
            d.qpos[ids] = centers[row]
            mj.mj_fwdPosition(m, d)
            mj.mj_jacSite(m, d, self.jac, None, self.tcp)
            J[row] = self.jac[:, ids]
            gap[row] = target-d.site_xpos[self.tcp]
        R = np.linalg.norm(J, axis=1)
        bound = np.linalg.norm(gap, axis=1)-np.sum(2*R*np.sin(h/2), axis=1)
        rest = np.sum(R*h*h, axis=1)*.5
        normals = [gap]
        for j in range(k):
            for i in range(j):
                rest += h[:, i]*R[:, j]*h[:, j]
                normals.append(np.cross(J[:, :, i], J[:, :, j]))
        for normal in normals:
            size = np.linalg.norm(normal, axis=1)
            unit = normal/np.maximum(1e-13, size)[:, None]
            projected = np.abs((gap*unit).sum(axis=1))
            for j in range(k):
                projected -= np.abs((J[:, :, j]*unit).sum(axis=1))*h[:, j]
            bound = np.maximum(bound, projected-rest)
        if not np.all(bound > TOLERANCE+PAD/2):
            raise AssertionError("MuJoCo did not confirm a geometric cut")
        self.counts["positions"] += n

    def collision(self, ids, repeat, point, box, status):
        if status == "contact":
            q = self.arm.degrees
            q[list(ids)] = point[:len(ids)]
            if not obstructed(self.arc, q.tolist(), list(zip(ids, box[:len(ids)], strict=True))):
                raise AssertionError("Endpoint contact not confirmed")
            self.counts["contacts"] += 1
            return
        # Check each order separately. For a repeated joint the first command
        # goes to the temporary value, its second command to the final value.
        moves = ids if repeat is None else (*ids, repeat)
        for order in sorted(set(permutations(moves))):
            checker = Orders(self.arc, ids, repeat)
            pose = list(map(float, self.arm.degrees))
            for step, j in enumerate(order):
                dest = len(ids) if j == repeat and j not in order[:step] else ids.index(j)
                if checker.edge(tuple(pose), j, dest, point, box) is None:
                    break
                pose[j] = dest
            else:
                raise AssertionError("An order survived an all-orders cut")
            self.counts["permutations"] += 1
        self.counts["blocked"] += 1


def audit_one(pair):
    task, previous = pair
    row = solve(task, auditing=True)
    counts = row.pop("audit")
    for key, value in json.loads(json.dumps(row, allow_nan=False)).items():
        if key != "ms" and previous[key] != value:
            raise AssertionError(f"Nonreproducible {key} for {row['seed']}")
    return dict(seed=row["seed"], **counts)


def load(folder):
    cfg = json.loads((folder/"config.json").read_text(encoding="utf8"))
    if cfg != {name: fingerprint(folder/name) for name in ("episodes.jsonl", "settings.json")}:
        raise ValueError("Changed log")
    if json.loads((folder/"settings.json").read_text(encoding="utf8")) != signature():
        raise ValueError("Different solver, data or environment")
    return records(folder/"episodes.jsonl")


def run(folder, output):
    rows = load(folder)
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        verified = []
        for entry in pool.map(audit_one, zip(tasks(), rows, strict=True)):
            verified.append(entry)
            if len(verified) % 64 == 0:
                print("Checked", len(verified), "scenes", flush=True)
    freeze(output, verified)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.input, args.output)
