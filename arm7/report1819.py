"""Verify the Phase 18.19 archive and measure paired effects by scene."""
import argparse
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile

import numpy as np

from .allpairs188 import allocation
from .audit12 import write_json
from .optimize185 import cost, waypoints
from .phase1819 import METHODS, SCHEDULE, VARIANTS, cases, signature
from .report18 import paired, won
from .report1817 import fixed_count, matched
from .robots17 import ROBOTS


def check(row, group, item, ms, repeat):
    if ((row["seed"], row["robot"], row["group"], row["budget"], row["repeat"])
            != (item["seed"], item["robot"], group, ms, repeat)
            or set(row["results"]) != set(METHODS)):
        raise ValueError("Unpaired run")
    start = np.array(item["scene"]["angles"])
    for method, r in row["results"].items():
        if (r["target"] != item["fixed_target"] or r["status"] not in ("verified", "no_plan")
                or not 0 <= r["ms"] < np.inf or r["checks"] < 0):
            raise ValueError("Wrong target or invalid measurements")
        if method == "refined" and not (0 <= r["refine_ms"] <= r["ms"]
                and 0 <= r["calls"] <= r["solutions"] <= r["restarts"]
                and 0 <= r["improvements"] <= r["tweaks"]):
            raise ValueError("Invalid refinement accounting")
        if method in VARIANTS:
            pairs = [tuple(p) for p in r["pairs"]]
            if (not 0 <= r["polish_ms"] <= r["ms"] or not 0 <= r["passes"] <= 2
                    or not 0 <= r["improvements"] <= r["tested"]
                    or len(set(pairs)) != len(pairs) or len(pairs) > r["tested"]
                    or any(not 1 <= j < k <= len(start) for j, k in pairs)
                    or (method == "order" and len(pairs) > 1)
                    or (r["tested"] and (not won(r) or r["first_extra"] != 2))):
                raise ValueError("Invalid scheduling counters")
        if not won(r):
            if (r["first_ms"] is not None or r["best_ms"] is not None
                    or any(k in r for k in ("path", "audit", "before", "raw"))):
                raise ValueError("Inconsistent failure")
            continue
        a = r["audit"]
        if (not 0 <= r["first_ms"] <= r["best_ms"] <= min(ms, r["ms"])
                or a["status"] != "pass" or not 0 <= a["error_mm"] <= 1
                or not 1 <= len(r["path"]) == a["commands"] <= 32):
            raise ValueError("Late or unverified path")
        paths = [(r["path"], a["rotation_deg"])]
        if method != "refined":
            d = int(np.count_nonzero(np.abs(start-r["target"]) > 1e-10))
            if (not 0 <= r["min_extra"] <= r["extra"] == a["commands"]-d <= r["first_extra"] <= 2
                    or not 0 <= r["first_deg"] < np.inf
                    or not isclose(a["rotation_deg"], r["upper_deg"], rel_tol=0., abs_tol=1e-7)
                    or (r["extra"] == r["first_extra"] and r["first_deg"]+1e-7 < r["upper_deg"])):
                raise ValueError("Inconsistent incumbent")
        else:
            key = "before"
            paths.append((r[key], r[key+"_deg"]))
            if len(r[key]) < len(r["path"]) or r[key+"_deg"]+1e-8 < a["rotation_deg"]:
                raise ValueError("Post-processing increased cost")
        for path, degrees in paths:
            if (any(not 1 <= j <= len(start) for j, _ in path)
                    or not isclose(cost(start, path)[1], degrees, rel_tol=0., abs_tol=1e-8)
                    or not np.allclose(waypoints(start, path)[-1], r["target"], rtol=0, atol=1e-8)):
                raise ValueError("Inconsistent path geometry")


def load(source):
    def get(name):
        blob = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        return blob.replace(b"\r\n", b"\n")

    files = {"config.json": get("config.json")}
    cfg = json.loads(files["config.json"])
    if (cfg["settings"] != signature()
            or set(cfg["logs"]) != {f"b{ms}-r{i}.jsonl" for ms, i in SCHEDULE}):
        raise ValueError("Incomplete experiment or changed inputs")
    runs = {}
    for ms, i in SCHEDULE:
        name = f"b{ms}-r{i}.jsonl"
        blob = files[name] = get(name)
        if hashlib.sha256(blob).hexdigest() != cfg["logs"][name]:
            raise ValueError("Log fingerprint mismatch")
        rows = [json.loads(line) for line in blob.splitlines()]
        for row, (group, item) in zip(rows, cases(ms), strict=True):
            check(row, group, item, ms, i)
        runs.setdefault(ms, []).append(rows)
    return runs, files


def stats(trials, rng):
    all_rows = [r for batch in trials for r in batch]
    common = list(matched(trials, METHODS))
    result = dict(n=len(trials[0]), repeats=len(trials), common_all=len(common),
                  methods={}, contrasts={})
    for i, m in enumerate(METHODS):
        flat = [r["results"][m] for r in all_rows]
        entry = dict(verified=[sum(won(r["results"][m]) for r in batch) for batch in trials],
                     robots={name: [sum(won(r["results"][m]) for r in batch if r["robot"] == name)
                                    for batch in trials] for name in ROBOTS},
                     mean_ms=float(np.mean([v["ms"] for v in flat])),
                     mean_checks=float(np.mean([v["checks"] for v in flat])),
                     late=sum(r["results"][m]["ms"] > r["budget"] for r in all_rows),
                     max_ms=max(v["ms"] for v in flat))
        if common:
            entry["common"] = dict(zip(("commands", "rotation_deg", "first_ms"),
                                      np.mean([v[i] for _, _, v in common], axis=0).tolist()))

        if m in VARIANTS:
            active = [v for v in flat if v["tested"]]
            entry.update(probed=len(active), final_polish=sum(v.get("stage") == "polish" for v in flat),
                         later_single=sum(v["extra"] == 1 for v in active),
                         mean_pairs=sum(len(v["pairs"]) for v in active)/max(1, len(active)),
                         mean_polish_ms=sum(v["polish_ms"] for v in active)/max(1, len(active)))
        result["methods"][m] = entry
    for ref, alt in (("anytime", "order"), ("anytime", "diverse"), ("anytime", "adaptive"),
                     ("order", "diverse"), ("diverse", "adaptive"), ("refined", "order"),
                     ("refined", "adaptive")):
        contrast = paired(trials, ref, alt, rng)
        contrast["equal"] = fixed_count(trials, (ref, alt), rng)
        changes = []
        for r in all_rows:
            a, b = (r["results"][m] for m in (ref, alt))
            if won(a) and won(b) and len(a["path"]) != len(b["path"]):
                changes.append(dict(seed=r["seed"], repeat=r["repeat"],
                                    delta=len(b["path"])-len(a["path"])))
        contrast["command_changes"] = changes
        result["contrasts"][ref+"_to_"+alt] = contrast
    return result


def double_splits(trials, rng):
    """Condition on observed K=2 for every scheduled method and Anytime in every run."""
    prior = json.loads(Path("examples/phase1818/summary.json").read_text(encoding="utf8"))
    minimum = {r["seed"]: r["k"] for r in prior["per_scene"]}
    methods = ("anytime", *VARIANTS)
    subset = [[r for r in batch if all(r["results"][m].get("extra") == 2
                                      for m in methods)] for batch in trials]
    shared = set.intersection(*({r["seed"] for r in batch} for batch in subset))
    subset = [[r for r in batch if r["seed"] in shared] for batch in subset]
    rows = [dict(seed=s, robot=name, prior_k=minimum.get(s),
                 degrees=dict(zip(methods, v[:, 1].tolist())))
            for name, s, v in matched(subset, methods)]
    result = dict(scenes=rows, n=len(rows), effects={})
    for key, seeds in (("all", shared), ("prior_k2", {s for s in shared if minimum.get(s) == 2}),
                       ("outside_pilot", shared.difference(minimum))):
        part = [[r for r in batch if r["seed"] in seeds] for batch in subset]
        result["effects"][key] = {m: fixed_count(part, ("anytime", m), rng) for m in VARIANTS}
    return result


def path_changes(trials):
    """Compare final paths from separate calls, including non-triggering queries."""
    rows = []
    for batch in trials:
        for r in batch:
            a, b = (r["results"][m] for m in ("anytime", "order"))
            if not (won(a) and won(b)) or a["extra"] != b["extra"]:
                continue
            saved = a["upper_deg"]-b["upper_deg"]
            if abs(saved) <= 1e-6:
                continue
            left, right = a["path"], b["path"]
            kind = "angle"
            if allocation(left) != allocation(right):
                kind = "allocation"
            elif [j for j, _ in left] != [j for j, _ in right]:
                kind = "order"
            rows.append(dict(seed=r["seed"], repeat=r["repeat"], change=kind,
                             tested=b["tested"], saved_deg=saved))
    return rows


def analyze(runs):
    rng = np.random.default_rng(1819)
    trials = runs[200]
    result = stats(trials, rng)
    result["double"] = double_splits(trials, rng)
    result["order_changes"] = path_changes(trials)
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.input.is_dir():
        runs, files = load(args.input)
    else:
        with ZipFile(args.input) as archive:
            runs, files = load(archive)
    summary = analyze(runs)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.output/"logs.zip", "x", ZIP_DEFLATED) as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    write_json(args.output/"summary.json", summary)
    print(summary["n"], {m: v["verified"] for m, v in summary["methods"].items()})
