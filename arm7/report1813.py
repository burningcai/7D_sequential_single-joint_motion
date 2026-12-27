"""Check the finite Pareto portfolios and compute paired development statistics."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit12 import fingerprint, records, write_json
from .phase1813 import DATA, DEFAULT, jobs, signature
from .report18 import bootstrap
from .timing1813 import Profile, envelope, frontier


def read(folder=DATA):
    cfg = json.loads((folder/"config.json").read_text(encoding="utf8"))
    if (cfg != {f: fingerprint(folder/f) for f in ("episodes.jsonl", "settings.json")}
            or json.loads((folder/"settings.json").read_text(encoding="utf8")) != signature()):
        raise ValueError("Changed inputs, solver or logs")
    rows = records(folder/"episodes.jsonl")
    for r, (group, item, lower, routes) in zip(rows, jobs(), strict=True):
        if ((r["group"], r["robot"], r["seed"], r["start"], r["lower"])
                != (group, item["robot"], item["seed"], item["scene"]["angles"], lower)
                or {p["source"]: p["path"] for p in archive(r)} != routes
                or ("travel" in routes) != bool(r["bound"])):
            raise ValueError("Development data mismatch")
        pool = r["initial"]+r["frontier"]
        for p in pool:
            costs = DEFAULT.cost(r["start"], p["path"])
            if (any(p[k] != v for k, v in costs.items()) or not 0 <= p["error_mm"] <= 1
                    or not lower <= p["commands"] == len(p["path"]) <= 32):
                raise ValueError("Invalid path cost or audit")
            if r["bound"] and len(p["path"]) == 3:
                if r["bound"]["lower_motion_s"] > p["motion_s"]+1e-8:
                    raise ValueError("Time bound exceeds a verified upper bound")
        if (frontier(pool) != r["frontier"] or envelope(r["frontier"]) != r["envelope"]
                or len({tuple(map(tuple, p["path"])) for p in pool}) != r["verified"]):
            raise ValueError("Inconsistent portfolio")
    return rows


def archive(row):
    return [p for p in row["initial"] if p["source"] != "interval"]


def fastest(plans):
    return min(plans, key=lambda p: (p["total_s"], p["commands"], p["rotation_deg"]))


def shortest(plans):
    return min(plans, key=lambda p: (p["commands"], p["rotation_deg"], p["motion_s"]))


def describe(rows):
    common = [r for r in rows if archive(r)]
    metrics = ("commands", "rotation_deg", "total_s")
    out = dict(n=len(rows), common=len(common), available=sum(bool(r["frontier"]) for r in rows),
               multiple=sum(len(r["frontier"]) > 1 for r in rows),
               delay_sensitive=sum(len(r["envelope"]) > 1 for r in rows))
    out["tight_before"] = sum(shortest(archive(r))["commands"] == r["lower"] for r in common)
    out["tight_after"] = sum(bool(r["frontier"]) and shortest(r["frontier"])["commands"] == r["lower"]
                             for r in rows)
    out["newly_tight"] = [r["seed"] for r in common
                          if shortest(archive(r))["commands"] > r["lower"]
                          and shortest(r["frontier"])["commands"] == r["lower"]]
    methods = dict(old_count=[shortest(archive(r)) for r in common],
                   old_time=[fastest(archive(r)) for r in common],
                   new_count=[shortest(r["frontier"]) for r in common],
                   new_time=[fastest(r["frontier"]) for r in common])
    for k, plans in methods.items():
        out[k] = {m: float(np.mean([p[m] for p in plans])) for m in metrics}
        out[k]["std_s"] = float(np.std([p["total_s"] for p in plans], ddof=1))
    for ref in ("old_count", "old_time", "new_count"):
        pairs = list(zip(methods[ref], methods["new_time"], strict=True))
        gain = np.array([p["total_s"]-q["total_s"] for p, q in pairs])
        if min(gain) < -1e-8:
            raise ValueError("Lost a faster option")
        ci = bootstrap(gain[:, None], [r["robot"] for r in common], np.random.default_rng(1813))
        out["vs_"+ref] = dict(faster=int(sum(gain > 1e-6)), mean_saved_s=float(gain.mean()),
                              ci95_s=ci[0], median_saved_s=float(np.median(gain)),
                              pct=float(100*gain.mean()/out[ref]["total_s"]),
                              more=sum(q["commands"] > p["commands"] for p, q in pairs))
    return out


def sensitivity(rows, profile):
    # Change only the clock. Keep the two archived paths fixed.
    delta = []
    for r in rows:
        plans = {p["source"]: profile.cost(r["start"], p["path"]) for p in archive(r)}
        delta.append(plans["travel"]["total_s"]-plans["previous"]["total_s"])
    return dict(speed=profile.speed, acceleration=profile.acceleration, delay_s=profile.delay,
                three_faster=sum(d < -1e-8 for d in delta), four_faster=sum(d > 1e-8 for d in delta),
                mean_delta_s=float(np.mean(delta)))


def analyze(rows):
    subset = [r for r in rows if r["bound"]]
    lower, upper, previous, travel = [], [], [], []
    for r in subset:
        pool = r["initial"]+r["frontier"]
        lower.append(r["bound"]["lower_motion_s"]+3*DEFAULT.delay)
        upper.append(min(p["total_s"] for p in pool if p["commands"] == 3))
        previous.append(next(p["total_s"] for p in pool if p["source"] == "previous"))
        travel.append(next(p["total_s"] for p in pool if p["source"] == "travel"))
    lo, hi, ref = map(np.asarray, (lower, upper, previous))
    profiles = [Profile(v, a, d) for v, a in ((45, 360), (90, 180), (90, 360), (90, 720), (180, 360))
                for d in (0., .05, .25, .5, 1., 2., 5.)]
    return dict(all=describe(rows), verified=sum(r["verified"] for r in rows),
                groups={g: describe([r for r in rows if r["group"] == g]) for g in ("dev", "fresh")},
                robots={g: describe([r for r in rows if r["robot"] == g])
                        for g in sorted({r["robot"] for r in rows})},
                expand_ms=np.percentile([r["expand_ms"] for r in rows], [50, 95]).tolist(),
                subset=dict(n=len(subset), previous_s=float(ref.mean()), travel_s=float(np.mean(travel)),
                            upper_s=float(hi.mean()), lower_s=float(lo.mean()),
                            four_bound=int(sum(lo > ref+1e-8)), three_witness=int(sum(hi < ref-1e-8)),
                            median_gap_s=float(np.median(hi-lo)), max_gap_s=float(max(hi-lo)),
                            audit={k: sum(r["bound"]["audit"][k] for r in subset)
                                   for k in subset[0]["bound"]["audit"]}),
                sensitivity=[sensitivity(subset, p) for p in profiles])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Choose a new file")
    write_json(args.output, analyze(read(args.input)))
