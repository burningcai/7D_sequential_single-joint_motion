"""Replay numerical proof trees without loading any solver results or search code."""
import argparse
from collections import defaultdict
import gzip
from hashlib import sha256
from itertools import combinations, product
import json
from pathlib import Path
from zipfile import ZipFile

import mujoco as mj
import numpy as np

from .native17 import native_model
from .solids1827 import Solids, require

ROOT = Path("examples/phase1827")
SOURCE = Path("examples/phase1822/logs.zip")
SEEDS = (37000015, 37000089, 37200055)
TOL = .001
GUARDS = {"baseline": 1e-8, "strict": 1e-5}


def catalogue(n):
    """Brute force all short words, grouped by sorted support and temporary axes."""
    table = defaultdict(lambda: defaultdict(list))
    for length in range(1, 5):
        for word in product(range(n), repeat=length):
            if all(x != y for x, y in zip(word, word[1:])):
                ids = tuple(sorted(set(word)))
                temp = tuple(j for j in ids for _ in range(word.count(j)-1))
                table[ids][temp].append(word)
    return table


def position_slack(world, scene, ids, boxes):
    """MuJoCo FK and spatial Jacobians. Check leaves in batches per support."""
    m, d = world.m, world.d
    tcp = m.site("tcp").id
    jac = np.empty((3, m.nq))
    centers = boxes.mean(axis=2)
    widths = np.deg2rad(np.diff(boxes, axis=2)[:, :, 0])/2
    points = np.empty((len(boxes), 3))
    columns = np.empty((len(boxes), len(ids), 3))
    d.qpos[:] = np.deg2rad(scene["angles"])
    for k, center in enumerate(centers):
        d.qpos[list(ids)] = np.deg2rad(center)
        mj.mj_fwdPosition(m, d)
        mj.mj_jacSite(m, d, jac, None, tcp)
        points[k] = d.site_xpos[tcp]
        columns[k] = jac[:, ids].T
    gap = scene["goal"]-points
    speeds = np.linalg.norm(columns, axis=2)
    error = np.linalg.norm(gap, axis=1)-np.sum(2*speeds*np.sin(widths/2), axis=1)
    rest = np.sum(speeds*widths**2, axis=1)/2
    directions = [gap]
    for a, b in combinations(range(len(ids)), 2):
        rest += widths[:, a]*widths[:, b]*speeds[:, b]
        directions.append(np.cross(columns[:, a], columns[:, b]))
    for direction in directions:
        lengths = np.linalg.norm(direction, axis=1, keepdims=True)
        unit = direction/np.maximum(lengths, 1e-13)
        distance = np.abs((gap*unit).sum(axis=1))
        delta = np.abs(columns @ unit[:, :, None])[:, :, 0]
        error = np.maximum(error, distance-np.sum(widths*delta, axis=1)-rest)
    require(np.all(np.isfinite(error) & (error > TOL+world.guard)), "Invalid position exclusion")
    return (error-TOL).tolist()


def check_cuts(world, scene, ids, temp, box, words, cuts):
    """Reconstruct each affected command from the actual word, including repeats."""
    require(type(cuts) is list and cuts, "Missing obstruction")
    covered = set()
    margins = []
    for key, w, a, b, point in cuts:
        require(type(key) is list and all(type(i) is int for i in key)
                and type(w) in (int, float) and np.isfinite(w), "Malformed cut")
        seen = None
        for word in words:
            step = len(key)-1
            if key and (step >= len(word) or word[step] != key[-1]
                        or sorted(word[:step]) != key[:-1]):
                continue
            bounds = [(x, x) for x in scene["angles"]]
            for i, j in enumerate(word):
                if j in word[i+1:]:
                    dest = box[len(ids)+temp.index(j)]
                else:
                    dest = box[ids.index(j)]
                if i == step:
                    # Monotonicity of median(src, dst, w) on each coordinate.
                    u, v = bounds[j], dest
                    bounds[j] = tuple(np.clip(w, min(x, y), max(x, y)) for x, y in zip(u, v))
                    break
                bounds[j] = dest
            if seen is None:
                margins.append(world.penetration(bounds, a, b, point))
                seen = bounds
            require(seen == bounds, "Ambiguous prefix")
            covered.add(word)
        require(seen is not None, "No such prefix")
    require(len(covered) == len(words), "Uncovered command order")
    return margins


def replay_tree(world, scene, ids, groups, root, limits):
    pending = [(root, tuple(limits[j] for j in ids), None)]
    positions, contacts = [], []
    leaves = repeats = 0
    while pending:
        node, box, temp = pending.pop()
        require(type(node) is list and node, "Missing node")
        tag = node[0]
        if type(tag) is int:
            require(0 <= tag < len(box) and len(node) == 3, "Broken partition")
            low, high = box[tag]
            mid = (low+high)/2
            require(low < mid < high, "Degenerate split")
            for child, part in zip(node[1:], ((low, mid), (mid, high)), strict=True):
                pending.append((child, box[:tag]+(part,)+box[tag+1:], temp))
        elif node == ["P"]:
            positions.append(box[:len(ids)])
        elif tag == "G":
            require(temp is None and len(ids) >= 3 and len(node) == 1+len(groups),
                    "Missing multiplicity group")
            for child, extra in zip(node[1:], sorted(groups), strict=True):
                pending.append((child, box+tuple(limits[j] for j in extra), extra))
        else:
            require(tag == "C" and len(node) == 2 and temp is not None, "Unknown leaf")
            leaves += 1
            repeats += int(bool(temp))
            contacts.extend(check_cuts(world, scene, ids, temp, box, groups[temp], node[1]))
    values = position_slack(world, scene, ids, np.array(positions)) if positions else []
    return values, contacts, leaves, repeats


def upper(world, scene, path, limits):
    q = scene["angles"].copy()
    require(len(q) == len(limits) and all(lo <= x <= hi for (lo, hi), x in zip(limits, q))
            and len(path) == 5, "Bad start or length")
    world.place(q)
    require(not world.d.ncon and np.linalg.norm(world.d.site("tcp").xpos-scene["goal"]) > TOL+world.guard,
            "Invalid start or zero-command solution")
    slack = [world.gap(a, b) for a, b in world.pairs]
    require(np.all(np.array(slack) > world.guard), "Unverified start")
    count = 0
    for axis, t in path:
        require(type(axis) is int and 1 <= axis <= len(q) and type(t) in (float, int),
                "Bad command")
        j = axis-1
        require(limits[j][0] <= t <= limits[j][1] and abs(q[j]-t) > 1e-10, "Invalid angle")
        residual = world.sweep(q, j, t)
        count += len(residual)
        slack.extend(residual)
        q[j] = t
    world.place(q)
    error = float(np.linalg.norm(world.d.site("tcp").xpos-scene["goal"]))
    require(not world.d.ncon and error < TOL-world.guard, "Invalid endpoint")
    return dict(error_mm=error*1000, intervals=count, min_separation_bound_m=float(min(slack)))


def verify(item, packet, mode="strict"):
    seed, scene = item["seed"], item["scene"]
    require(packet["seed"] == seed and seed in SEEDS, "Wrong case")
    world = Solids(native_model(item["robot"], scene, controller=True), GUARDS[mode])
    limits = list(map(tuple, np.rad2deg(world.m.jnt_range).tolist()))
    table = catalogue(len(limits))
    require(len(packet["trees"]) == len(table), "Missing support")
    path = upper(world, scene, packet["path"], limits)
    position, contact = [], []
    leaves = repeats = words = 0
    for ids, node in zip(sorted(table, key=lambda k: (len(k), k)), packet["trees"], strict=True):
        p, c, n, r = replay_tree(world, scene, ids, table[ids], node, limits)
        position.extend(p)
        contact.extend(c)
        leaves += n
        repeats += r
        words += sum(map(len, table[ids].values()))
    sensitivity = []
    for pad in [1e-8, 1e-7, 1e-6, 1e-5, 1e-4]:
        sensitivity.append(dict(guard_m=pad, position_failed=int(np.sum(np.array(position) <= pad)),
                                cuts_failed=int(np.sum(np.array(contact) <= pad)),
                                upper_slack_pass=min(TOL-path["error_mm"]/1000,
                                                     path["min_separation_bound_m"]) > pad))
    return dict(seed=seed, robot=item["robot"], mode=mode, guard_m=world.guard,
                supports=len(table), reduced_words=words,
                positions=len(position), collision_leaves=leaves, temporary_leaves=repeats,
                cuts=len(contact), min_position_m=min(position), min_contact_m=min(contact),
                upper=path, sensitivity=sensitivity, lower_bound=5, upper_bound=5)


def read_cases():
    with ZipFile(SOURCE) as z:
        return {s["seed"]: s for s in map(json.loads, z.read("scenes.jsonl").splitlines())
                if s["seed"] in SEEDS}


def audit(root):
    cases = read_cases()
    rows = []
    for mode, seed in product(GUARDS, SEEDS):
        data = gzip.decompress((root/mode/f"{seed}.json.gz").read_bytes())
        row = verify(cases[seed], json.loads(data), mode)
        row["tree_and_path_sha256"] = sha256(data).hexdigest()
        rows.append(row)
    return dict(source_sha256=sha256(SOURCE.read_bytes()).hexdigest(),
                mujoco=mj.__version__, numpy=np.__version__, rows=rows)


def compare(actual, archived):
    """Check archive identity and findings after the independent replay."""
    require(actual["source_sha256"] == archived["source_sha256"], "Scene archive changed")
    for row, saved in zip(actual["rows"], archived["rows"], strict=True):
        for k in ("seed", "robot", "mode", "guard_m", "tree_and_path_sha256", "supports",
                  "reduced_words", "positions", "collision_leaves", "temporary_leaves",
                  "cuts", "lower_bound", "upper_bound", "sensitivity"):
            require(row[k] == saved[k], f"Archive mismatch: {k}")
        for k in ("min_position_m", "min_contact_m"):
            require(abs(row[k]-saved[k]) < 1e-10, f"Margin mismatch: {k}")
        for k, value in row["upper"].items():
            require(abs(value-saved["upper"][k]) < 1e-9, f"Upper mismatch: {k}")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path)
    args = parser.parse_args()
    report = audit(args.input)
    if (args.input/"summary.json").is_file():
        compare(report, json.loads((args.input/"summary.json").read_bytes()))
    result = json.dumps(report, ensure_ascii=False, allow_nan=False, indent=2)
    if args.output:
        with args.output.open("x", encoding="utf8", newline="\n") as f:
            f.write(result+"\n")
    else:
        print(result)
