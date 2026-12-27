"""Compare two planners on the same scenarios, conditioning path costs on joint success."""
import argparse
import json
from pathlib import Path

import numpy as np

from .audit12 import records, write_json


def compare(rows, budget, left, right):
    common = []
    only_left = only_right = 0
    for row in rows:
        pair = {r["method"]: r for r in row["results"] if r["budget"] == budget}
        a, b = pair[left], pair[right]
        x, y = a["status"] == "verified", b["status"] == "verified"
        only_left += x and not y
        only_right += y and not x
        if x and y:
            common.append((a["audit"], b["audit"]))
    keys = ("commands", "rotation_deg", "motion_s", "switches", "clearance_mm", "error_mm")
    return dict(count=len(rows), budget=budget, left=left, right=right, both=len(common),
                only_left=only_left, only_right=only_right,
                neither=len(rows)-len(common)-only_left-only_right,
                means={name: {k: float(np.mean([r[i][k] for r in common])) for k in keys}
                       for i, name in enumerate((left, right))} if common else None)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True, help="Root of the four paired runs")
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    report = {}
    for group in ("standard", "hard", "narrow", "dense"):
        root = args.input/group
        config = json.loads((root/"metrics.json").read_text())["config"]
        rows = records(root/"episodes.jsonl")
        if len(rows) != config["count"] or len({row["seed"] for row in rows}) != len(rows):
            p.error(f"Invalid cohort {group}")
        report[group] = [compare(rows, b, "rrt", other) for b in config["budgets"]
                         for other in ("ik8", "refine", "detour")]
    write_json(args.output, report)


if __name__ == "__main__":
    main()
