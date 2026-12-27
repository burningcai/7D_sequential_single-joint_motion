"""Recompute the fresh-scene validation from a directory or archived logs."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .audit12 import write_json
from .optimize185 import cost, waypoints
from .phase1820 import METHODS, ROBOTS, SCHEDULE, check_scenes, orders, signature
from .report18 import bootstrap, paired, won
from .report1817 import matched


def check(row, item, order, ms, repeat):
    if ((row["seed"], row["robot"], row["budget"], row["repeat"], tuple(row["results"]))
            != (item["seed"], item["robot"], ms, repeat, order)):
        raise ValueError("Unmatched scene, schedule or method order")
    start = np.asarray(item["scene"]["angles"])
    goal = item["fixed_target"]
    changed = int(np.count_nonzero(abs(start-goal) > 1e-10))
    for m, v in row["results"].items():
        if (v["target"] != goal or not 0 <= v["ms"] < np.inf or v["checks"] < 0
                or v["status"] not in ("verified", "no_plan")):
            raise ValueError("Invalid query")
        if m == "order" and not (
                0 <= v["polish_ms"] <= v["ms"] and v["passes"] in (0, 1)
                and 0 <= v["improvements"] <= v["tested"]
                and len(v["pairs"]) == int(v["tested"] > 0)
                and all(1 <= j < k <= len(start) for j, k in v["pairs"])
                and (not v["tested"] or (v["passes"] and won(v) and v["first_extra"] == 2))):
            raise ValueError("Inconsistent fixed-pair search")
        if not won(v):
            if (v["first_ms"] is not None or v["best_ms"] is not None
                    or any(key in v for key in ("path", "audit", "extra", "upper_deg"))):
                raise ValueError("Inconsistent failure")
            continue
        a, path = v["audit"], v["path"]
        if (not 0 <= v["first_ms"] <= v["best_ms"] <= min(ms, v["ms"])
                or a["status"] != "pass" or not 0 <= a["error_mm"] <= 1.
                or not 1 <= len(path) == a["commands"] <= 32
                or not 0 <= v["min_extra"] <= v["extra"] == len(path)-changed <= v["first_extra"] <= 2
                or not 0 <= v["first_deg"] < np.inf
                or (v["extra"] == v["first_extra"] and v["upper_deg"] > v["first_deg"]+1e-7)):
            raise ValueError("Late or inconsistent solution")
        if (any(not 1 <= j <= len(start) or not np.isfinite(x) for j, x in path)
                or not np.allclose(waypoints(start, path)[-1], goal, atol=1e-8, rtol=0.)
                or not isclose(cost(start, path)[1], a["rotation_deg"], abs_tol=1e-8, rel_tol=0.)
                or not isclose(v["upper_deg"], a["rotation_deg"], abs_tol=1e-7, rel_tol=0.)):
            raise ValueError("Path cost or endpoint mismatch")


def load(source):
    def read(name):
        data = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        return data.replace(b"\r\n", b"\n")

    files = {"config.json": read("config.json")}
    cfg = json.loads(files["config.json"])
    if set(cfg["logs"]) != {"settings.json", "scenes.jsonl", *(f"r{i}.jsonl" for _, i in SCHEDULE)}:
        raise ValueError("Incomplete experiment")
    for name, digest in cfg["logs"].items():
        files[name] = read(name)
        if hashlib.sha256(files[name]).hexdigest() != digest:
            raise ValueError("Fingerprint mismatch: "+name)
    if json.loads(files["settings.json"]) != signature():
        raise ValueError("Protocol, source or model changed")
    scenes = [json.loads(line) for line in files["scenes.jsonl"].splitlines()]
    check_scenes(scenes)
    trials = []
    for ms, repeat in SCHEDULE:
        rows = [json.loads(line) for line in files[f"r{repeat}.jsonl"].splitlines()]
        for row, scene, order in zip(rows, scenes, orders(repeat), strict=True):
            check(row, scene, order, ms, repeat)
        trials.append(rows)
    return trials, files


def savings(rows, rng):
    if not rows:
        return dict(n=0)
    values = np.array([r["saved_deg"] for r in rows])
    names = [r["robot"] for r in rows]
    return dict(n=len(rows), mean=float(values.mean()), median=float(np.median(values)),
                ci95=bootstrap(values[:, None], names, rng)[0],
                trimmed=float(np.sort(values)[:-2].mean()) if len(rows) > 2 else None,
                improved=int(sum(values > 1e-6)), tied=int(sum(abs(values) <= 1e-6)),
                worse=int(sum(values < -1e-6)),
                degrees={m: float(np.mean([r[m] for r in rows])) for m in METHODS})


def evaluate(trials, rng):
    double = {block[0]["seed"] for block in zip(*trials, strict=True)
              if all(v.get("extra") == 2 for r in block for v in r["results"].values())}
    scenes = [dict(seed=s, robot=name, double=s in double,
                   anytime=float(v[0, 1]), order=float(v[1, 1]), saved_deg=float(v[0, 1]-v[1, 1]))
              for name, s, v in matched(trials, METHODS, equal=True)]
    rows = [r for batch in trials for r in batch]
    methods = {}
    for m in METHODS:
        flat = [r["results"][m] for r in rows]
        methods[m] = dict(verified=[sum(won(r["results"][m]) for r in batch) for batch in trials],
                          mean_ms=float(np.mean([v["ms"] for v in flat])),
                          max_ms=max(v["ms"] for v in flat),
                          mean_checks=float(np.mean([v["checks"] for v in flat])),
                          late_exit=sum(v["ms"] > r["budget"] for v, r in zip(flat, rows)))
    active = [r["results"]["order"] for r in rows if r["results"]["order"]["tested"]]
    changes = []
    for r in rows:
        a, b = (r["results"][m] for m in METHODS)
        if won(a) != won(b) or (won(a) and len(a["path"]) != len(b["path"])):
            changes.append(dict(seed=r["seed"], repeat=r["repeat"], tested=b["tested"],
                                anytime=len(a["path"]) if won(a) else None,
                                order=len(b["path"]) if won(b) else None))
    deltas = [c["order"]-c["anytime"] for c in changes if c["order"] and c["anytime"]]
    contrast = paired(trials, *METHODS, rng)
    both = sum(c["both"] for c in contrast["counts"])
    result = dict(n=len(trials[0]), repeats=len(trials), methods=methods, paired=contrast,
                  commands=dict(fewer=sum(d < 0 for d in deltas), equal=both-len(deltas),
                                more=sum(d > 0 for d in deltas)), changes=changes,
                  equal=savings(scenes, rng), double=savings([r for r in scenes if r["double"]], rng),
                  probed=len(active), polish_won=sum(v.get("stage") == "polish" for v in active),
                  polish_ms=float(np.mean([v["polish_ms"] for v in active])) if active else None)
    return result, scenes


def analyze(trials):
    rng = np.random.default_rng(1820)
    result, scenes = evaluate(trials, rng)
    result["robots"] = {name: evaluate([[r for r in batch if r["robot"] == name]
                                         for batch in trials], rng)[0] for name in ROBOTS}
    result["scenes"] = sorted(scenes, key=lambda r: r["saved_deg"], reverse=True)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    if args.input.is_dir():
        trials, files = load(args.input)
    else:
        with ZipFile(args.input) as archive:
            trials, files = load(archive)
    report = analyze(trials)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.output/"logs.zip", "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    write_json(args.output/"summary.json", report)
    print(report["commands"], report["equal"])
