"""Recheck one archived minimum-command witness. Use --view for MuJoCo playback."""
import argparse
from pathlib import Path

from .audit12 import records
from .phase1826 import ROOT, inputs
from .replay189 import play
from .report1826 import summary


def select(seed, root=ROOT):
    summary(root)
    record = next((r for r in records(root/"cases.jsonl") if r["seed"] == seed), None)
    if not record or record["lower"] != record["upper"]:
        raise ValueError("No closed interval for this seed")
    item = next(scene for scene, _, _ in inputs() if scene["seed"] == seed)
    key = next(k for k in ("fresh", "prior") if record[k] and len(record[k]["path"]) == record["upper"])
    witness = record[key]
    target = list(item["scene"]["angles"])
    for j, angle in witness["path"]:
        target[j-1] = angle
    event = dict(minimum_commands=record["lower"], source=key,
                 path=witness["path"], archived_error_mm=witness["error_mm"])
    return item, target, event


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--seed", type=int, required=True)
    parser.add_argument("--view", action="store_true")
    args = parser.parse_args()
    play(*select(args.seed, args.input), view=args.view)
