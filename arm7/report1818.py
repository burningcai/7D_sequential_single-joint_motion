"""Check the nested feasible sets, timing snapshots and archived development witnesses."""
import argparse
import json
from math import isclose
from pathlib import Path

import numpy as np

from .allpairs188 import allocations
from .audit12 import fingerprint, records, write_json
from .optimize185 import cost, waypoints
from .phase1818 import (EPSILON, MODES, REPEATS, TIMES, allocation, checked, inputs,
                        native_model, placed, signature)

DATA = Path("examples/phase1818")
TOL = 1e-7


def order(entry):
    return [j for j, _ in entry["path"]]


def check(item, entry):
    start = np.asarray(item["scene"]["angles"])
    path, a = entry["path"], entry["audit"]
    if (a["status"] != "pass" or not 0 <= a["error_mm"] <= 1
            or not 0 < a["commands"] == len(path) <= 32
            or any(not 1 <= j <= len(start) for j in order(entry))
            or not np.allclose(waypoints(start, path)[-1], item["fixed_target"], atol=1e-8, rtol=0.)
            or not isclose(cost(start, path)[1], a["rotation_deg"], abs_tol=TOL)
            or entry["axes"] != list(allocation(path))
            or not isclose(entry.get("upper_deg", a["rotation_deg"]), a["rotation_deg"], abs_tol=TOL)):
        raise ValueError("Invalid archived path or audit")


def inspect(job, row, trials, *, replay=False):
    item, path, refined = job
    goal = item["fixed_target"]
    start = item["scene"]["angles"]
    d = len(start)
    ref, proof, stages = row["reference"], row["proof"], row["stages"]
    if (row["seed"] != item["seed"] or row["robot"] != item["robot"]
            or row["target"] != goal or path != ref["path"] or row["refined_deg"] != refined
            or proof["seed"] != row["seed"] or proof["target"] != goal
            or proof["active_joints"] != list(range(1, d+1)) or tuple(stages) != MODES
            or len(trials) != REPEATS):
        raise ValueError("Unmatched case or reference")
    if proof["excluded"] and (proof["unresolved"] or len(proof["leaf_counts"]) != d):
        raise ValueError("Incomplete exclusion")
    if order(stages["fixed"]) != order(ref) or stages["reorder"]["axes"] != ref["axes"]:
        raise ValueError("Changed a fixed joint order or allocation")
    full = stages["all"]
    families = full["families"]
    if ([tuple(f["axes"]) for f in families] != allocations(start, goal)
            or full["initial_axes"] != ref["axes"]
            or min(f["lower_deg"] for f in families) != full["lower_deg"]
            or min(f["upper_deg"] for f in families if f["upper_deg"] is not None) != full["upper_deg"]
            or not any(f["axes"] == full["axes"] and f["upper_deg"] == full["upper_deg"]
                       for f in families)):
        raise ValueError("Inconsistent allocation coverage")
    paths = [ref, *row.get("superseded", [])]
    prev = ref["audit"]["rotation_deg"]
    for s in stages.values():
        lo, hi = s["lower_deg"], s["upper_deg"]
        if (not 0 <= lo <= hi <= prev+TOL or len(s["path"]) != d+2
                or not isclose(hi-lo, s["gap_deg"], abs_tol=TOL)
                or (s["stop"] == "bounded") != (hi-lo <= EPSILON+1e-10)):
            raise ValueError("Inconsistent nested costs")
        paths.append(s)
        prev = hi
    shorter = proof.get("warm_4000ms")
    if shorter and shorter["status"] == "verified":
        if (proof.get("reason") != "surviving_cell" or shorter["target"] != goal
                or len(shorter["path"]) != d+1):
            raise ValueError("Inconsistent shorter-path witness")
        paths.append(dict(shorter, axes=list(allocation(shorter["path"]))))
    for repeat, trial in enumerate(trials, 1):
        if (trial["seed"] != row["seed"] or trial["repeat"] != repeat
                or set(trial["checkpoints"]) != set(map(str, TIMES))):
            raise ValueError("Unpaired time curve")
        stamp, best = 0., (np.inf, np.inf)
        for event in trial["changes"]:
            key = cost(np.asarray(start), event["path"])
            if (not stamp <= event["ms"] <= min(trial["elapsed_ms"], TIMES[-1])
                    or key >= best or key[0] != event["commands"]
                    or not isclose(key[1], event["upper_deg"], abs_tol=TOL)):
                raise ValueError("Nonmonotone incumbent history")
            stamp, best = event["ms"], key
        for ms in TIMES:
            event = trial["checkpoints"][str(ms)]
            last = next((e for e in reversed(trial["changes"]) if e["ms"] <= ms), None)
            if last is None and event is None:
                continue
            if (not event or not last or not last["ms"] <= event["ms"] <= ms
                    or event["path"] != last["path"] or event["commands"] != len(event["path"])
                    or event["extra"] != len(event["path"])-d
                    or not 0 <= event["min_extra"] <= event["extra"] <= 2
                    or (proof["excluded"] and event["extra"] < 2)
                    or (event["extra"] == 2 and event["upper_deg"] < full["lower_deg"]-TOL)):
                raise ValueError("Checkpoint inconsistent with timing or offline bound")
            if (event["min_extra"] == event["extra"]) != (event["gap_deg"] is not None):
                raise ValueError("Unexpected gap for the reported command bound")
            if event["gap_deg"] is not None and not (
                    0 <= event["lower_deg"] <= event["upper_deg"] and
                    isclose(event["upper_deg"]-event["lower_deg"], event["gap_deg"], abs_tol=TOL)):
                raise ValueError("Inconsistent online cost bound")
            paths.append(event)
    if replay:
        arm = placed(item["robot"], item["scene"], goal)
        model = native_model(item["robot"], item["scene"])
    seen = set()
    for entry in paths:
        check(item, entry)
        key = tuple(map(tuple, entry["path"]))
        if replay and key not in seen:
            checked(item, arm, model, key, "replay")
        seen.add(key)
    return len(seen)


def supplement(folder, detail, rows):
    from .tighten1818 import settings

    cfg = json.loads((detail/"config.json").read_text(encoding="utf8"))
    log = detail/"detail.jsonl"
    if cfg != dict(settings=settings(folder), log=fingerprint(log)):
        raise ValueError("Changed probe configuration or archive")
    todo = [row for row in rows if any(row["stages"][m]["stop"] != "bounded" for m in MODES[:2])]
    for row, extra in zip(todo, records(log), strict=True):
        expected = [m for m in MODES[:2] if row["stages"][m]["stop"] != "bounded"]
        if row["seed"] != extra["seed"] or list(extra["stages"]) != expected:
            raise ValueError("Unpaired probe results")
        for key, stage in extra["stages"].items():
            prior = row["stages"][key]
            if (stage["lower_deg"] < prior["lower_deg"]-TOL
                    or stage["upper_deg"] > prior["upper_deg"]+TOL):
                raise ValueError("Supplement failed to retain prior bounds")
            row.setdefault("superseded", []).append(prior)
            row["stages"][key] = stage


def load(folder, *, replay=False, detail=None):
    meta = json.loads((folder/"config.json").read_text(encoding="utf8"))
    names = ["episodes.jsonl"]+[f"r{i}.jsonl" for i in range(1, REPEATS+1)]
    if (meta["settings"] != signature()
            or meta["logs"] != {name: fingerprint(folder/name) for name in names}):
        raise ValueError("Inputs or logs changed")
    logs = [records(folder/name) for name in names]
    jobs = inputs()
    if detail is None and (folder/"detail").is_dir():
        detail = folder/"detail"
    if detail is not None:
        for job, row, *trials in zip(jobs, *logs, strict=True):
            inspect(job, row, trials)
        supplement(folder, detail, logs[0])
    count = 0
    for job, row, *trials in zip(jobs, *logs, strict=True):
        count += inspect(job, row, trials, replay=replay)
    return logs[0], logs[1:], count


def effects(row):
    previous = row["reference"]["audit"]["rotation_deg"]
    lo = previous
    out = {}
    for mode, s in row["stages"].items():
        out[mode] = dict(saved_deg=previous-s["upper_deg"],
                         min_deg=max(0., lo-s["upper_deg"]),
                         max_deg=max(0., previous-s["lower_deg"]))
        previous, lo = s["upper_deg"], s["lower_deg"]
    return out


def mean(values):
    return float(np.mean(values)) if values else None


def analyze(rows, runs, count):
    result = dict(n=len(rows), distinct_paths=count, per_scene=[], times={})
    doubles = [r for r in rows if r["proof"]["excluded"]]
    result["k2"] = len(doubles)
    result["k2_reference_deg"] = mean([r["reference"]["audit"]["rotation_deg"] for r in doubles])
    result["k2_offline_deg"] = mean([r["stages"]["all"]["upper_deg"] for r in doubles])
    result["k2_refined_deg"] = mean([r["refined_deg"] for r in doubles])
    result["matches_200"] = sum(t["checkpoints"]["200"] is not None and
                                t["checkpoints"]["200"]["path"] == r["reference"]["path"]
                                for trial in runs for r, t in zip(rows, trial, strict=True))
    result["stages"] = {}
    for mode in MODES:
        gains = [effects(row)[mode] for row in doubles]
        result["stages"][mode] = dict(mean_saved_deg=mean([g["saved_deg"] for g in gains]),
                                       strict=sum(g["min_deg"] > TOL for g in gains),
                                       bounded=sum(r["stages"][mode]["stop"] == "bounded" for r in doubles))
    for row, *trials in zip(rows, *runs, strict=True):
        proof = row["proof"]
        k = 2 if proof["excluded"] else (
            1 if proof.get("warm_4000ms", {}).get("status") == "verified" else None)
        scene = dict(seed=row["seed"], robot=row["robot"], k=k, effects=effects(row),
                     reference_deg=row["reference"]["audit"]["rotation_deg"],
                     refined_deg=row["refined_deg"], checkpoints={})
        scene["bounds"] = {mode: {key: s[key] for key in ("axes", "lower_deg", "upper_deg", "gap_deg")}
                           for mode, s in row["stages"].items()}
        scene["first_shorter_ms"] = [
            next((e["ms"] for e in t["changes"] if e["extra"] == 1), None) for t in trials]
        for ms in TIMES:
            events = [r["checkpoints"][str(ms)] for r in trials]
            scene["checkpoints"][str(ms)] = [
                None if not e else dict(k=e["extra"], deg=e["upper_deg"], stage=e["stage"],
                                         bounded=e["gap_deg"] is not None and e["gap_deg"] <= EPSILON+1e-8)
                for e in events]
        result["per_scene"].append(scene)
    for ms in TIMES:
        key = str(ms)
        pairs = [(r, t["checkpoints"][key]) for trial in runs for r, t in zip(rows, trial, strict=True)]
        valid = [(r, e) for r, e in pairs if e is not None]
        same = [(r, e) for r, e in valid if r["proof"]["excluded"]]
        result["times"][key] = dict(available=len(valid), shorter=sum(e["extra"] == 1 for _, e in valid),
            confirmed=sum(e["min_extra"] == e["extra"] for _, e in valid),
            bounded=sum(e["gap_deg"] is not None and e["gap_deg"] <= EPSILON+1e-8 for _, e in valid),
            k2_queries=len(same), k2_deg=mean([e["upper_deg"] for _, e in same]),
            k2_gap_to_offline_deg=mean([e["upper_deg"]-r["stages"]["all"]["upper_deg"] for r, e in same]))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--detail", type=Path, help="Supplement folder, defaults to INPUT/detail if present")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    report = analyze(*load(args.input, replay=args.replay, detail=args.detail))
    write_json(args.output, report)
    print(report["n"], report["k2"], report["distinct_paths"], report["stages"])
    print(json.dumps(report["times"], indent=2))
