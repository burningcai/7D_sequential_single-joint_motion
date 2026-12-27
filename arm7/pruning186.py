"""Isolate interval pruning on a fixed prefix of K=2 candidates, outside timed trials."""
import argparse
from pathlib import Path
from zipfile import ZipFile

from .audit12 import records, write_json
from .baselines import Budget
from .multisplit186 import DoubleBridge, MultiSplit
from .phase18 import NativeArc, placed
from .report186 import SOURCE, read_runs


class ExactOnly(DoubleBridge):
    """Keep identical state/edge caches, disable both kinds of interval rejection."""

    def vertex(self, q, variable):
        key = q.tobytes()
        if key not in self.vertices:
            d = self.p.probe
            d.qpos[:] = q
            self.arm.check_position(d)
            self.vertices[key] = not d.ncon
        return self.vertices[key]

    def edge(self, q, j, t):
        key = (q.tobytes(), j), t
        if key not in self.edges:
            self.edges[key] = self.arc.check(q, j+1, t).free
        return self.edges[key]


class EndPrefix(Exception):
    pass


def measure(item, goal, bridge, limit):
    class Limited(bridge):
        def try_angles(self, *args):
            if self.attempts >= limit:
                raise EndPrefix
            return super().try_angles(*args)

    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    arc = NativeArc(arm)
    arm.meter = Budget(ms=60000)
    p = MultiSplit(arc, goal)
    p.forward = p.subsets()
    p.backward = p.subsets(reverse=True)
    d = Limited(p)
    checks, queries, start = p.meter.checks, arc.queries, p.meter.elapsed
    try:
        d.run()
    except EndPrefix:
        pass
    return dict(ms=p.meter.elapsed-start, checks=p.meter.checks-checks,
                distance_queries=arc.queries-queries, attempts=d.attempts, skipped=d.skipped,
                path=p.best)


def compare(rows, limit=2000):
    items = {r["seed"]: r for r in records(SOURCE)}
    out = []
    for r in rows:
        v = r["results"]["multi"]
        if "pairs" not in v:
            continue
        entry = dict(seed=r["seed"])
        order = [("plain", ExactOnly), ("pruned", DoubleBridge)]
        if len(out) % 2:
            order.reverse()
        for key, cls in order:
            entry[key] = measure(items[r["seed"]], v["target"], cls, limit)
        entry["same"] = all(entry["plain"][k] == entry["pruned"][k] for k in ("attempts", "path"))
        out.append(entry)
    return dict(limit=limit, rows=out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with ZipFile(args.archive) as z:
        runs, _ = read_runs(z)
    result = compare(runs[0])
    write_json(args.output, result)
    for mode in ("plain", "pruned"):
        print(mode, {k: sum(r[mode][k] for r in result["rows"])
                     for k in ("attempts", "checks", "distance_queries", "ms", "skipped")})
    print("Differences:", [r["seed"] for r in result["rows"] if not r["same"]])
