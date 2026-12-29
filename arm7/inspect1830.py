"""Post-run diagnostics only. The primary comparison is frozen in report1830."""
import argparse
from collections import Counter
import json
from pathlib import Path
from zipfile import ZipFile

from .phase1830 import ROOT, placed, witness_audits
from .report1830 import load, snapshot


def diagnose(rows):
    pairs, extra = Counter(), Counter()
    different = 0
    for row in rows:
        for run in row["runs"]:
            a, b = (snapshot(run[m], 1000) for m in ("full", "generic_bb"))
            different += int(a[0] != b[0])
            left, right = a[0] == a[1], b[0] == b[1]
            pairs["both" if left and right else "full" if left else "generic_bb" if right else "neither"] += 1
            if left and not right:
                extra[a[1]] += 1
    return dict(pairs=dict(pairs), different_lower=different, full_only_lengths=dict(extra))


def replay_archive(root, rows):
    with ZipFile(root/"logs.zip") as z:
        inputs = map(json.loads, z.read("scenes.jsonl").splitlines())
    total, worst = 0, 0.
    for item, row in zip(inputs, rows, strict=True):
        # JSON converts tuple paths into lists. Restore hashable paths for deduplication.
        runs = [{m: dict(path=tuple(map(tuple, v["path"]))) for m, v in run.items()}
                for run in row["runs"]]
        result = witness_audits(item, placed(item["robot"], item["scene"]), runs)
        for new, old in zip(result, row["audits"], strict=True):
            if (new["path"] != tuple(map(tuple, old["path"]))
                    or abs(new["error_mm"]-old["error_mm"]) > 1e-8):
                raise ValueError(f"Replay mismatch at seed {item['seed']}")
            worst = max(worst, new["error_mm"])
            total += 1
    return dict(replayed=total, max_error_mm=worst)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    parser.add_argument("--replay", action="store_true")
    args = parser.parse_args()
    rows, _ = load(args.root)
    print(json.dumps(diagnose(rows)))
    if args.replay:
        print(json.dumps(replay_archive(args.root, rows)))
