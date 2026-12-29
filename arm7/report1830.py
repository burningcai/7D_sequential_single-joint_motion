"""Validate all frozen paired runs before computing the prespecified contrasts."""
import argparse
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .audit12 import fingerprint, write_json
from .audit1822 import table
from .cover1825 import TYPES
from .phase1830 import (CUTS, DRAWS, METHODS, N, REPS, ROBOTS, ROOT, SEED, history,
                        schedule, settings)

METRICS = ("own", "fixed", "path")
WORK = ("boxes", "local", "position", "collision", "sweeps", "checks", "queries", "unknown_arcs")


def snapshot(v, ms):
    lower, upper = 1, None
    for k, stage in enumerate(v["stages"], 1):
        if stage["ms"] > ms:
            break
        if stage["status"] == "EXCLUDED" and k == lower:
            lower += 1
        if stage["status"] == "VERIFIED":
            upper = k
    return lower, upper


def validate(v, method, n):
    stages = v["stages"]
    if (v["stop"] not in ("witness", "timeout", "depth")
            or not 0 <= v["ms"] < np.inf or len(stages) > 4
            or any(type(v[key]) is not int or v[key] < 0 for key in WORK)
            or (method == "no_box_collision" and v["collision"])):
        raise ValueError("Bad status or work")
    prev = 0
    for k, s in enumerate(stages, 1):
        if (not prev <= s["ms"] <= min(v["ms"], CUTS[-1])
                or s["status"] not in ("VERIFIED", "EXCLUDED", "UNKNOWN")):
            raise ValueError("Illegal timestamp or status")
        prev = s["ms"]
        if s["status"] == "VERIFIED":
            if k != len(stages) or len(v["path"]) != k:
                raise ValueError("Length mismatch")
            continue
        if set(s["parts"]) != set(TYPES[k-1]):
            raise ValueError("Incomplete layer")
        opened = False
        for part in s["parts"].values():
            if (any(type(x) is not int or x < 0 for x in part.values())
                    or part["roots"]+part["split"] != part["position"]+part["collision"]+part["unknown"]):
                raise ValueError("Open frontier")
            opened |= bool(part["unknown"])
        if opened != (s["status"] == "UNKNOWN"):
            raise ValueError("Incorrect exclusion")
        if method == "generic_bb" and sum(x["roots"] for x in s["parts"].values()) != n*(n-1)**(k-1):
            raise ValueError("Missing words")
    _, upper = snapshot(v, CUTS[-1])
    stop = "witness" if upper else "depth" if len(stages) == 4 else "timeout"
    if (v["stop"] != stop or bool(v["path"]) != bool(upper)
            or (stop == "timeout" and v["ms"] < CUTS[-1])):
        raise ValueError("Mismatched stop reason")


def validate_row(item, row):
    if (row["seed"] != item["seed"] or row["robot"] != item["robot"]
            or len(row["runs"]) != REPS):
        raise ValueError("Missing pair")
    paths, lower, totals = set(), 1, []
    for i, run in enumerate(row["runs"]):
        if tuple(run) != schedule(item, i):
            raise ValueError("Schedule changed")
        for m, v in run.items():
            validate(v, m, len(item["scene"]["angles"]))
            lo, hi = snapshot(v, CUTS[-1])
            lower = max(lower, lo)
            if hi:
                paths.add(tuple(map(tuple, v["path"])))
                totals.append(hi)
    audits = row["audits"]
    if (len(paths) != len(audits) or paths != {tuple(map(tuple, a["path"])) for a in audits}
            or any(a["status"] != "pass" or not 0 <= a["error_mm"] <= 1 for a in audits)
            or (totals and lower > min(totals))):
        raise ValueError("Contradictory witness or missing audit")


def load(root):
    if json.loads((root/"lock.json").read_bytes()) != settings():
        raise ValueError("Configuration changed")
    if (root/"hashes.json").is_file():
        if json.loads((root/"hashes.json").read_bytes()) != hashes(root):
            raise ValueError("Archive mismatch")
    with ZipFile(root/"logs.zip") as z:
        source = json.loads(z.read("source.json"))
        raw = z.read("scenes.jsonl").replace(b"\r\n", b"\n")
        if (sha256(raw).hexdigest() != source["scenes"]
                or fingerprint(root/"lock.json") != source["lock"]):
            raise ValueError("Changed scenes or protocol")
        items = list(map(json.loads, raw.splitlines()))
        rows = list(map(json.loads, z.read("trials.jsonl").splitlines()))
        attempts = z.read("attempts.txt").decode().splitlines()
    old = history(items)
    for item, row in zip(items, rows, strict=True):
        validate_row(item, row)
    return rows, dict(previous=old, launches=attempts, audits=sum(len(r["audits"]) for r in rows))


def paired(rows, ms):
    calls = []
    for row in rows:
        for i, run in enumerate(row["runs"], 1):
            bounds = {m: snapshot(v, ms) for m, v in run.items()}
            common = min((u for l, u in bounds.values() if u), default=None)
            for m in METHODS:
                lo, hi = bounds[m]
                calls.append(dict(robot=row["robot"], seed=row["seed"], repeat=i, method=m, ms=ms,
                                  lower=lo, upper=hi, pool=common, gap=hi-lo if hi else None,
                                  own=int(lo == hi), fixed=int(lo == common), path=int(bool(hi))))
    return calls


def summary(rows, ms):
    calls = paired(rows, ms)
    mat = np.array([[r[k] for k in METRICS] for r in calls]).reshape(
        len(ROBOTS), N, REPS, len(METHODS), len(METRICS))
    stats = {}
    for j, name in enumerate(METHODS):
        x = mat[:, :, :, j]
        gaps = [r["gap"] for r in calls if r["method"] == name and r["gap"] is not None]
        stats[name] = dict(zip(METRICS, x.sum(axis=(0, 1, 2)).tolist(), strict=True),
                           by_robot=dict(zip(ROBOTS, x[:, :, :, 0].sum(axis=(1, 2)).tolist())),
                           gap_when_finite=float(np.mean(gaps)) if gaps else None,
                           unknown_upper=len(rows)*REPS-len(gaps))
    # Resample within robot. All methods, times and repeats stay paired.
    delta = (mat[:, :, :, :1]-mat[:, :, :, 1:]).mean(axis=2)
    rng = np.random.default_rng(SEED)
    draws = np.zeros((DRAWS, len(METHODS)-1, len(METRICS)))
    for robot in delta:
        for block in np.array_split(draws, 100):
            block += robot[rng.integers(0, N, size=(len(block), N))].mean(axis=1)
    ci = np.percentile(draws*100/len(ROBOTS), [2.5, 97.5], axis=0)
    contrasts = {}
    for j, m in enumerate(METHODS[1:]):
        contrasts[m] = {}
        for k, metric in enumerate(METRICS):
            a = delta[:, :, j, k]
            contrasts[m][metric] = dict(pp=float(100*a.mean()), ci=ci[:, j, k].tolist(),
                                        positive=int((a > 0).sum()), negative=int((a < 0).sum()),
                                        tied=int((a == 0).sum()))
    return dict(methods=stats, full_minus=contrasts), calls


def quantiles(values):
    return dict(mean=float(np.mean(values)), p50=float(np.median(values)),
                p95=float(np.percentile(values, 95)), maximum=float(np.max(values)))


def compute(root):
    rows, info = load(root)
    cuts, data = {}, []
    for ms in CUTS:
        cuts[str(ms)], calls = summary(rows, ms)
        data.extend(calls)
    work = {}
    for m in METHODS:
        runs = [r[m] for row in rows for r in row["runs"]]
        work[m] = dict(stops=dict(Counter(v["stop"] for v in runs)),
                       elapsed_ms=quantiles([v["ms"] for v in runs]),
                       excess_ms=quantiles([max(0, v["ms"]-CUTS[-1]) for v in runs]),
                       **{k: quantiles([v[k] for v in runs]) for k in WORK})
    effect = cuts["1000"]["full_minus"]["generic_bb"]["own"]
    return dict(**info, scenes=len(rows), runs=len(rows)*REPS*len(METHODS), primary=effect,
                confirms_advantage=effect["ci"][0] > 0, cuts=cuts, work=work), table(data)


def hashes(root):
    return {name: (sha256((root/name).read_bytes()).hexdigest() if name.endswith(".zip")
                   else fingerprint(root/name)) for name in
            ("lock.json", "logs.zip", "summary.json", "snapshots.csv")}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--export", action="store_true")
    args = parser.parse_args()
    report, csv = compute(args.root)
    if args.export:
        if any((args.root/f).exists() for f in ("hashes.json", "summary.json", "snapshots.csv")):
            raise ValueError("Use an empty export location")
        write_json(args.root/"summary.json", report)
        (args.root/"snapshots.csv").write_text(csv, encoding="utf8", newline="")
        write_json(args.root/"hashes.json", hashes(args.root))
    print(json.dumps(report["primary"]), report["runs"], "runs")
