"""Compare numerical bounds for the original order and the full ordering graph."""
import argparse
import json
from pathlib import Path

from .audit12 import fingerprint, records, write_json
from .phase187 import INPUTS, NativeArc, cases, native_model, placed, summarize, validate

DATA = Path("examples/phase187")


def load(folder):
    meta = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    log = folder/"episodes.jsonl"
    if (meta["log_sha256"] != fingerprint(log)
            or meta["inputs"] != {p.as_posix(): fingerprint(p) for p in INPUTS}):
        raise ValueError("Development inputs or log changed")
    rows = records(log)
    if summarize(rows, meta["time_ms"])["methods"] != meta["methods"]:
        raise ValueError("Archive and summary disagree")
    return rows


def contrast(row):
    original = row["reference"]
    cold, fixed, reordered = (row["results"][m] for m in ("cold", "fixed", "reorder"))
    if any(v["target"] != original["target"] or v.get("status") != "verified"
           for v in (cold, fixed, reordered)):
        raise ValueError("Requires three verified routes to the same endpoint")
    order = [j for j, _ in original["path"]]
    if (any([j for j, _ in v["path"]] != order for v in (cold, fixed))
            or sorted(j for j, _ in reordered["path"]) != sorted(order)):
        raise ValueError("Mismatched command multiplicities")
    # Intersect two valid enclosures of the same fixed-order optimum.
    lo = max(fixed["lower_deg"], cold["lower_deg"])
    hi = min(fixed["upper_deg"], cold["upper_deg"])
    if lo > hi+1e-8 or reordered["lower_deg"] > hi+1e-8:
        raise ValueError("Contradictory cost bounds")
    return dict(seed=row["seed"], robot=row["robot"], axes=row["axes"], commands=len(order),
                fewer_excluded=row["fewer_excluded"], original_deg=original["audit"]["rotation_deg"],
                fixed_deg=[lo, hi], reorder_deg=[reordered["lower_deg"], reordered["upper_deg"]],
                guaranteed_saving_deg=max(0., lo-reordered["upper_deg"]),
                possible_saving_deg=max(0., hi-reordered["lower_deg"]))


def playback_row(row, mode):
    from .demo import playback
    item = next(c[0] for c in cases() if c[0]["seed"] == row["seed"])
    result = row["reference"] if mode == "previous" else row["results"][mode]
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    validate(item, mode, NativeArc(arm), native_model(item["robot"], item["scene"]),
             dict(target=result["target"]), result["path"])
    for g, body in enumerate(arm.model.geom_bodyid):
        arm.model.geom_group[g] = 0
        if arm.model.body(body).name.startswith("obstacle"):
            arm.model.geom_rgba[g] = (.95, .26, .14, .8)
        elif body:
            arm.model.geom_rgba[g] = (.35, .64, .85, 1.) if body % 2 else (.82, .9, .95, 1.)
    with playback(arm, True, mark_goal=True) as frame:
        arm.execute(result["path"], frame)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--output", type=Path)
    mode.add_argument("--seed", type=int)
    p.add_argument("--view", choices=["previous", "fixed", "reorder"])
    args = p.parse_args()
    rows = load(args.input)
    if args.output:
        if args.view:
            p.error("--view requires --seed")
        write_json(args.output, [contrast(r) for r in rows])
    else:
        row = next((r for r in rows if r["seed"] == args.seed), None)
        if row is None:
            p.error("Unknown development seed")
        print(json.dumps(contrast(row), indent=2))
        if args.view:
            playback_row(row, args.view)
