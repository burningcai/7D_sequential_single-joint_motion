"""Find strict gaps between distinct joints and commands in archived development plans."""
import argparse
import csv
from collections import Counter
from pathlib import Path

from .report1813 import read, shortest


def support(start, plan):
    """Return net changed axes and all axes used, with no angular rounding."""
    end = list(start)
    used = set()
    for joint, angle in plan["path"]:
        if not 1 <= joint <= len(end):
            raise ValueError("Invalid one-based joint index")
        end[joint - 1] = angle
        used.add(joint)
    return sum(a != b for a, b in zip(start, end)), len(used)


def audit(rows):
    counts = Counter()
    witnesses = []
    for row in rows:
        counts["scenes"] += 1
        if not row["frontier"]:
            counts["no_upper"] += 1
            continue
        best = shortest(row["frontier"])
        lower, upper = row["lower"], best["commands"]
        if upper < lower:
            raise ValueError("Feasible path below lower bound")
        counts["tight" if lower == upper else "open"] += 1

        # A dominated plan may still witness a smaller set of used axes.
        pool = row["initial"] + row["frontier"]
        start = row["start"]
        plan = min(pool, key=lambda p: (support(start, p)[1], p["commands"], p["rotation_deg"]))
        changed, used = support(start, plan)
        if used >= lower:
            continue
        counts["gap_tight" if lower == upper else "gap_open"] += 1
        if lower == upper and support(start, best)[1] < lower:
            counts["gap_on_selected_shortest"] += 1
        witnesses.append(dict(
            seed=row["seed"], robot=row["robot"], group=row["group"],
            changed=changed, used=used, lower=lower, upper=upper,
            witness_commands=plan["commands"], source=plan["source"],
            joints="-".join(str(j) for j, _ in plan["path"]), error_mm=plan["error_mm"],
        ))
    return dict(counts), witnesses


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, default=Path("runs/phase1815/support_gap.csv"))
    output = parser.parse_args().output
    counts, witnesses = audit(read())
    if not witnesses:
        raise ValueError("No strict gaps found in the development archive")
    output.parent.mkdir(parents=True, exist_ok=True)
    with output.open("w", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(witnesses[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(witnesses)
    print(counts)
    print("used, lower, upper:", Counter((w["used"], w["lower"], w["upper"]) for w in witnesses))


if __name__ == "__main__":
    main()
