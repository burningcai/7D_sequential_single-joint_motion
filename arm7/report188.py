"""Validate saved allocation coverage and replay Phase 18.8 development results."""
import argparse
import json
from math import isclose, isfinite
from pathlib import Path

from .allpairs188 import allocation, allocations
from .audit12 import fingerprint, records
from .compare187 import playback_row
from .phase188 import (DATA, EPSILON, SOURCES, NativeArc, inputs, native_model, placed,
                       summarize, validate)


def check(row, case, *, replay=False):
    item, goal, prior, shorter = case
    start = item["scene"]["angles"]
    d = sum(abs(a-b) > 1e-10 for a, b in zip(start, goal, strict=True))
    k = 1 if shorter else 2
    proof = row["count_check"]
    if (row["target"] != goal or row["active"] != d or row["k"] != k
            or any(row[key] != item[key] for key in ("seed", "robot", "group"))
            or not proof["excluded"] or proof["unresolved"] or len(proof["leaf_counts"]) != d
            or row["reference_deg"] != prior["audit"]["rotation_deg"]
            or row["reference_commands"] != prior["audit"]["commands"]):
        raise ValueError("Unmatched scene, endpoint or command-count audit")
    upper, lower = row["upper_deg"], row["lower_deg"]
    if (not 0 <= lower <= upper or not isfinite(upper)
            or not isclose(upper-lower, row["gap_deg"], abs_tol=1e-8)
            or (row["stop"] == "bounded") != (row["gap_deg"] <= EPSILON+1e-10)
            or row["status"] != "verified" or row["audit"]["status"] != "pass"
            or not 0 <= row["audit"]["error_mm"] <= 1.
            or row["audit"]["commands"] != d+k or len(row["path"]) != d+k
            or allocation(row["path"]) != tuple(row["axes"])
            or not isclose(upper, row["audit"]["rotation_deg"], abs_tol=1e-8)):
        raise ValueError("Invalid path or cost bounds")
    if k == 1:
        base = sum(abs(a-b) for a, b in zip(start, goal))
        if (row["families"] or not isclose(base+proof["max_extra_deg"], lower, abs_tol=1e-8)
                or row["path"] != shorter["path"]):
            raise ValueError("Inconsistent single-split check")
    else:
        families = row["families"]
        if (proof["max_extra_deg"] is not None or [tuple(f["axes"]) for f in families]
                != allocations(start, goal) or tuple(row["initial_axes"]) != allocation(prior["path"])):
            raise ValueError("Incomplete allocation coverage")
        if (min(f["lower_deg"] for f in families) != lower
                or min(f["upper_deg"] for f in families if f["upper_deg"] is not None) != upper
                or not any(f["axes"] == row["axes"] and f["upper_deg"] == upper for f in families)
                or any(not 0 <= f["lower_deg"] <= row["reference_deg"]+1e-8 or
                       (f["upper_deg"] is not None and f["lower_deg"] > f["upper_deg"])
                       for f in families)
                or any(sum(f[key] for f in families) != row[key] for key in ("cells", "checks"))
                or not isclose(row["saved_deg"], row["reference_deg"]-upper, abs_tol=1e-8)
                or not isclose(row["min_saved_deg"], max(0., prior["lower_deg"]-upper), abs_tol=1e-8)):
            raise ValueError("Inconsistent family bounds")
    if replay:
        arc = NativeArc(placed(item["robot"], item["scene"], goal))
        verified = validate(item, "archive", arc, native_model(item["robot"], item["scene"]),
                            dict(target=goal), row["path"])
        if not isclose(verified["audit"]["rotation_deg"], upper, abs_tol=1e-8):
            raise ValueError("Replay cost mismatch")


def load_results(folder, *, replay=False):
    log = folder/"episodes.jsonl"
    meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    if (meta["inputs"] != {p.as_posix(): fingerprint(p) for p in SOURCES}
            or meta["log_sha256"] != fingerprint(log) or meta["epsilon_deg"] != EPSILON):
        raise ValueError("Changed sources, tolerance or log")
    rows = records(log)
    for row, case in zip(rows, inputs(), strict=True):
        check(row, case, replay=replay)
    if summarize(rows) != meta["results"]:
        raise ValueError("Summary mismatch")
    return rows


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=DATA)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--view", choices=("previous", "all"))
    parser.add_argument("--replay", action="store_true", help="Recheck all paths without GUI")
    args = parser.parse_args()
    rows = load_results(args.input, replay=args.replay)
    if args.seed is None:
        if args.view:
            parser.error("--view requires --seed")
        print(json.dumps(summarize(rows), indent=2))
    else:
        row = next((r for r in rows if r["seed"] == args.seed), None)
        if row is None:
            parser.error("Unknown development seed")
        print(json.dumps({k: v for k, v in row.items() if k not in ("families", "count_check")},
                         indent=2))
        if args.view:
            prior = next(c[2] for c in inputs() if c[0]["seed"] == args.seed)
            playback_row(dict(seed=args.seed, reference=prior, results={"all": row}), args.view)
