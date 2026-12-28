"""Generate fresh fourth-layer exclusion trees. Only verify1827 may accept them."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
import gzip
from itertools import combinations, permutations
import json
from math import dist, radians, sin
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .intervals import cross, sub
from .native_arc175 import NativeArc
from .sets175 import placed
from .triples1812 import Geometry

PADS = {"baseline": 2e-7, "strict": 1.1e-5}


@lru_cache(None)
def routes(axes, extra):
    out = []
    for word in sorted(set(permutations(axes+extra))):
        if all(a != b for a, b in zip(word, word[1:])):
            out.append(tuple(tuple(sorted(word[:i]))+(j,) for i, j in enumerate(word)))
    return out


class Writer:
    def __init__(self, arm, pad):
        self.pad = pad
        self.geo = Geometry(arm)
        self.arc = NativeArc(arm)
        self.initial = [[x, x] for x in arm.degrees.tolist()]
        self.hit = lru_cache(80000)(self.sweep)

    def sweep(self, q, j, target):
        return self.arc.check(np.deg2rad(q), j+1, target)

    def ball(self, intervals):
        arc = self.arc
        q = [(a+b)*.5 for a, b in intervals]
        d = arc.d
        d.qpos[:] = np.deg2rad(q)
        arc.arm.check_position(d)
        for hit in d.contact:
            if hit.dist >= -self.pad:
                continue
            a, b = sorted(map(int, hit.geom), key=arc.owner.__getitem__, reverse=True)
            if arc.owner[a] < 0:
                continue
            x = hit.pos.tolist()
            p, r = arc._ball(a, x)
            if r < self.pad:
                continue
            if b == arc.floor:
                depth = r+d.geom_xpos[b, 2]-p[2]
            else:
                y, s = arc._ball(b, x)
                if s < self.pad:
                    continue
                depth = r+s-dist(p, y)
            for j in range(arc.owner[b]+1, arc.owner[a]+1):
                lo, hi = intervals[j]
                if hi > lo:
                    speed = np.linalg.norm(cross(d.xaxis[j], sub(p, d.xanchor[j])))
                    depth -= 2*sin(radians((hi-lo)/4))*speed
            if depth > self.pad:
                return [a, b, x]

    def edge(self, key, seq):
        j = key[-1]
        pose = [s[key[:-1].count(i)] for i, s in enumerate(seq)]
        src, dst = pose[j], seq[j][key.count(j)]
        q = tuple((a+b)*.5 for a, b in pose)
        t = sum(dst)*.5
        hit = self.hit(q, j, t)
        if hit.angle is None:
            return None
        left, right = sorted((src, dst))
        lo, hi = left[1], right[0]
        probes = [float(hit.angle), t, q[j]]
        if hi > lo:
            probes.extend(sorted((lo+(hi-lo)*i/32 for i in range(1, 32)),
                                 key=lambda x: abs(x-hit.angle)))
        for angle in probes:
            pose[j] = tuple(sorted((a, b, angle))[1] for a, b in zip(src, dst))
            ball = self.ball(pose)
            if ball:
                return [list(key), angle, *ball]

    def obstruction(self, axes, extra, box):
        seq = [[p] for p in self.initial]
        for j, domain in zip(extra+axes, box[len(axes):]+box[:len(axes)]):
            seq[j].append(domain)
        end = self.ball([s[-1] for s in seq])
        if end:
            return [[[], 0, *end]]
        checked = {}
        cuts = []
        for route in routes(axes, extra):
            if any(checked.get(k) for k in route):
                continue
            for k in route:
                if k not in checked:
                    checked[k] = self.edge(k, seq)
                if checked[k]:
                    cuts.append(checked[k])
                    break
            else:
                return None
        return cuts

    def build(self, size):
        roots = []
        pending = []
        for axes in combinations(range(len(self.initial)), size):
            node = []
            roots.append(node)
            pending.append((axes, self.geo.limits[list(axes)].tolist(), None, node))
        for depth in range(90):
            if not pending:
                return roots
            if len(pending) > 150000:
                raise ValueError("Unresolved frontier")
            batch = np.array([w[0] for w in pending])
            domains = np.array([w[1][:size] for w in pending])
            lower, spans = self.geo.bounds(batch, domains)
            if not np.isfinite(lower).all():
                raise ValueError("Invalid geometry")
            later = []
            for (axes, box, extra, node), lb, span in zip(pending, lower, spans, strict=True):
                if lb > .001+self.pad:
                    node.append("P")
                    continue
                if extra is None and size >= 3 and sum(span) <= .055:
                    node.append("G")
                    for rep in [()]+([(j,) for j in axes] if size == 3 else []):
                        child = []
                        node.append(child)
                        later.append((axes, box+self.geo.limits[list(rep)].tolist(), rep, child))
                    continue
                if extra is not None:
                    cuts = self.obstruction(axes, extra, box)
                    if cuts:
                        node.extend(["C", cuts])
                        continue
                weights = span.tolist()
                if extra:
                    weights.append(.001*(box[-1][1]-box[-1][0]))
                j = int(np.argmax(weights))
                a, b = box[j]
                mid = (a+b)*.5
                node.append(j)
                for pair in ([a, mid], [mid, b]):
                    child = []
                    node.append(child)
                    later.append((axes, box[:j]+[pair]+box[j+1:], extra, child))
            pending = later
        raise ValueError(f"Unresolved at depth cap: {len(pending)} {pending[0][:3]}")


def generate(task):
    item, path, root, pad = task
    writer = Writer(placed(item["robot"], item["scene"]), pad)
    trees = []
    for size in range(1, 5):
        trees.extend(writer.build(size))
        print(item["seed"], size, len(trees), flush=True)
    packet = dict(seed=item["seed"], path=path, trees=trees)
    raw = json.dumps(packet, separators=(",", ":"), allow_nan=False).encode()
    (root/f"{item['seed']}.json.gz").write_bytes(gzip.compress(raw, mtime=0))


def run(root):
    root.mkdir(parents=True, exist_ok=False)
    with ZipFile("examples/phase1822/logs.zip") as z:
        scenes = {s["seed"]: s for s in map(json.loads, z.read("scenes.jsonl").splitlines())}
    log = Path("examples/phase1826/cases.jsonl")
    tasks = []
    for mode, pad in PADS.items():
        (root/mode).mkdir()
        tasks.extend((scenes[r["seed"]], r["prior"]["path"], root/mode, pad)
                     for r in map(json.loads, log.read_bytes().splitlines()) if r["lower"] == 5)
    with ProcessPoolExecutor(3) as pool:
        list(pool.map(generate, tasks))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
