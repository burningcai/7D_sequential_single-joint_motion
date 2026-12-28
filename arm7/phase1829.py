"""Retrospective timing of frozen motion paths, in degrees and milliseconds."""
import argparse
from dataclasses import asdict, dataclass
from hashlib import sha256
from math import ceil, isfinite, radians, sqrt
from pathlib import Path

import numpy as np

from .audit12 import write_json
from .audit1822 import DATA, read, table
from .report18 import DRAWS, won
from .sets175 import placed

ROOT = Path("examples/phase1829")
PAIRS = {"position": [("guard64", "sparse"), ("first64", "sparse"), ("sparse_direct", "sparse")],
         "blocked": [("refined", "anytime"), ("rrt_opt", "anytime"), ("anytime", "order")]}
LIMITS = {"position": (1000, 2000, 3000, 5000), "blocked": (2000, 4000, 6000, 8000)}
EPS = 1e-7
SEED = 1829


@dataclass(frozen=True)
class Cost:
    speed: float = 90.
    command: float = 10.
    switch: float = 40.
    hop: float = 0.
    acceleration: float = 0.
    tick: float = 0.

    def __post_init__(self):
        if (not all(isfinite(v) and v >= 0 for v in asdict(self).values())
                or not self.speed or (self.acceleration and self.tick)):
            raise ValueError("Invalid timing model")

    def segment(self, degrees):
        if self.tick:
            return self.tick*ceil(radians(degrees)/radians(self.speed*self.tick/1000))
        if not self.acceleration:
            return degrees*1000/self.speed
        if degrees <= self.speed**2/self.acceleration:
            return 2000*sqrt(degrees/self.acceleration)
        return 1000*(degrees/self.speed+self.speed/self.acceleration)


MODELS = {f"fixed_{c}": Cost(command=min(c, 10), switch=max(c-10, 0))
          for c in (0, 10, 25, 50, 100, 200, 500)}
MODELS.update(slow30=Cost(speed=30), slow60=Cost(speed=60), tick10=Cost(tick=10),
              accel180=Cost(acceleration=180), accel360=Cost(acceleration=360),
              accel720=Cost(acceleration=720), hop25=Cost(hop=25), hop100=Cost(hop=100))


@dataclass(frozen=True)
class Motion:
    degrees: tuple
    switches: int
    hops: int
    ticks: int

    def time(self, c):
        # Reproduce the controller's subtraction in radians at the original tick rate.
        if c.tick == 10 and c.speed == 90:
            drive = 10*self.ticks
        else:
            drive = sum(c.segment(d) for d in self.degrees)
        return drive+len(self.degrees)*c.command+self.switches*c.switch+self.hops*c.hop


def motion(start, path):
    q, angles = list(start), []
    last = None
    switches = hops = ticks = 0
    for j, target in path:
        if type(j) is not int or not 1 <= j <= len(q) or not isfinite(target):
            raise ValueError("Bad command")
        old = q[j-1]
        d = abs(target-old)
        if not isfinite(d) or d <= 1e-10:
            raise ValueError("Invalid motion")
        angles.append(d)
        ticks += ceil(abs(np.deg2rad(target)-np.deg2rad(old))/np.deg2rad(.9))
        if last is not None and last != j:
            switches += 1
            hops += abs(j-last)
        q[j-1], last = target, j
    return Motion(tuple(angles), switches, hops, ticks)


def records(items, trials):
    for item, *rounds in zip(items, *trials, strict=True):
        for row in rounds:
            for name, v in row["results"].items():
                entry = dict(group=item["group"], robot=item["robot"], seed=item["seed"],
                             repeat=row["repeat"], method=name, solved=won(v), plan_ms=v["ms"])
                if won(v):
                    p = motion(item["scene"]["angles"], v["path"])
                    n, rotation = len(p.degrees), sum(p.degrees)
                    if abs(rotation-v["audit"]["rotation_deg"]) > 1e-7 or p.switches != n-1:
                        raise ValueError("Rotation mismatch or non-reduced path")
                    entry.update(commands=n, switches=p.switches, hops=p.hops, degrees=rotation,
                                 **{k: p.time(c) for k, c in MODELS.items()})
                yield entry


def crossover(base, commands):
    """Region where base + commands * cost > 0 for nonnegative cost."""
    if abs(commands) < EPS:
        return ("always" if base > EPS else "never" if base < -EPS else "tie"), None
    if abs(base) < EPS:
        base = 0.
    root = -base/commands
    if root < 0:
        return ("always" if commands > 0 else "never"), None
    return ("above" if commands > 0 else "below"), abs(root)


def intervals(values, robots):
    # Same resampled scenes for every model and metric, with fixed stratum sizes.
    rng = np.random.default_rng(SEED)
    draws = np.zeros((DRAWS, values.shape[1]))
    for name in sorted(set(robots)):
        part = values[np.array(robots) == name]
        for block in np.array_split(draws, 50):
            ids = rng.integers(len(part), size=(len(block), len(part)))
            block += part[ids].sum(axis=1)
    return np.percentile(draws/len(values), [2.5, 97.5], axis=0).T


def effect(a, b, ci):
    delta = a-b
    fast, slow = int(sum(delta > EPS)), int(sum(delta < -EPS))
    return dict(ref_ms=float(a.mean()), alt_ms=float(b.mean()), saved_ms=float(delta.mean()),
                saved_pct=float(100*delta.mean()/a.mean()), interval_ms=ci.tolist(),
                faster=fast, tied=len(a)-fast-slow, slower=slow,
                quantiles_ms=np.percentile(delta, [5, 50, 95]).tolist())


def contrast(group, rows, ref, alt):
    fields = ["commands", "switches", "hops", "degrees", "plan_ms", *MODELS]
    paired = []
    robots, stats, detail = [], {}, []
    for seed, calls in rows.items():
        pair = [[calls[m, i] for i in (1, 2, 3)] for m in (ref, alt)]
        a, b = [all(v["solved"] for v in batch) for batch in pair]
        robot = pair[0][0]["robot"]
        counts = stats.setdefault(robot, dict(both=0, ref_only=0, alt_only=0, neither=0))
        counts[("neither", "alt_only", "ref_only", "both")[2*a+b]] += 1
        if not (a and b):
            continue
        means = np.array([[[v[k] for k in fields] for v in batch] for batch in pair]).mean(axis=1)
        paired.append(means)
        robots.append(robot)
        changes = dict(zip(fields, (means[0]-means[1]).tolist(), strict=True))
        how, at = crossover(changes["fixed_0"], changes["commands"])
        detail.append(dict(group=group, reference=ref, candidate=alt, robot=robot, seed=seed,
                           faster_when=how, threshold_ms=at, **changes))
    raw = np.array(paired)
    a, b = raw[:, 0, :], raw[:, 1, :]
    i = fields.index("fixed_0")
    # Do not combine first-solution time with a later, improved trajectory.
    times = np.concatenate([raw[:, :, i:], raw[:, :, i:]+raw[:, :, i-1:i]], axis=2)
    ci = intervals(times[:, 0]-times[:, 1], robots)
    metrics = {key: effect(times[:, 0, k], times[:, 1, k], ci[k])
               for k, key in enumerate([*MODELS, *("total_"+s for s in MODELS)])}
    by_robot = {}
    for name in stats:
        mask = np.array(robots) == name
        by_robot[name] = dict(**stats[name], saved_ms={
            k: float((a-b)[mask, fields.index(k)].mean()) for k in MODELS})
    diff = (a-b).mean(axis=0)
    base = {key: float(diff[j]) for j, key in enumerate(fields[:i])}
    return dict(group=group, reference=ref, candidate=alt, paired=len(a), scenes=len(rows),
                by_robot=by_robot, mean_difference=base, metrics=metrics), detail


def summarize(calls):
    tables = {g: {} for g in PAIRS}
    methods = {}
    for r in calls:
        g, name = r["group"], r["method"]
        row = tables[g].setdefault(r["seed"], {})
        key = (name, r["repeat"])
        if key in row:
            raise ValueError("Duplicate call")
        row[key] = r
        s = methods.setdefault(name, dict(group=g, calls=0, solved=0, commands=0,
                                          completed={str(t): 0 for t in LIMITS[g]}))
        s["calls"] += 1
        if r["solved"]:
            s["solved"] += 1
            s["commands"] += r["commands"]
            for t in LIMITS[g]:
                s["completed"][str(t)] += int(r["plan_ms"]+r["fixed_50"] <= t)
    pairs, details = [], []
    for g, comparisons in PAIRS.items():
        for ref, alt in comparisons:
            pair, rows = contrast(g, tables[g], ref, alt)
            pairs.append(pair)
            details.extend(rows)
    report = dict(source_sha256=sha256((DATA/"logs.zip").read_bytes()).hexdigest(),
                  models={k: asdict(c) for k, c in MODELS.items()}, bootstrap_seed=SEED,
                  draws=DRAWS, methods=methods, pairs=pairs)
    return report, details


def check_controller(items, trials):
    """Replay first-round examples using the controller's own MuJoCo clock."""
    samples = []
    for item, row in zip(items, trials[0], strict=True):
        if item["seed"] not in (37000006, 37100070, 37200060):
            continue
        for method in ("guard64", "sparse"):
            arm = placed(item["robot"], item["scene"])
            v = row["results"][method]
            path = v["path"]
            p = motion(item["scene"]["angles"], path)
            start = arm.data.time
            arm.execute(path)
            measured = (arm.data.time-start)*1000
            if (abs(measured-10*p.ticks) > 1e-6
                    or not np.allclose(arm.degrees, v["target"], rtol=0, atol=1e-8)):
                raise ValueError("Controller replay mismatch")
            samples.append(dict(seed=item["seed"], method=method, repeat=1, ticks=p.ticks,
                                sim_ms=measured, order=[j for j, _ in path]))
    if len(samples) != 6:
        raise ValueError("Missing controller cases")
    return samples


def run(root):
    items, trials, _ = read(DATA)  # verifies original archive, schedule and endpoints
    calls = list(records(items, trials))
    report, details = summarize(calls)
    report["controller_replay"] = check_controller(items, trials)
    root.mkdir(parents=True, exist_ok=False)
    for name, rows in [("calls", calls), ("pairs", details)]:
        fields = dict.fromkeys(max(rows, key=len))
        (root/f"{name}.csv").write_text(table([fields | r for r in rows]), encoding="utf8", newline="")
    write_json(root/"summary.json", report)
    for p in report["pairs"]:
        print(p["reference"], p["candidate"], p["paired"], p["metrics"]["fixed_50"]["saved_ms"])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    run(parser.parse_args().output)
