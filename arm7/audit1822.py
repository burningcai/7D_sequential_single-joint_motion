"""Trace numerical exclusions and verified upper bounds back to individual test scenes."""
import argparse
import csv
from io import StringIO
import json
from math import comb
from pathlib import Path
from zipfile import ZipFile

from . import phase1821 as p
from .report1822 import load

DATA = Path("examples/phase1822")


def check_cover(item, record):
    """Every excluded layer must have a closed accounting, including A-B-A."""
    result = record["search"]
    stages = result["stages"]
    if list(stages) != [str(i) for i in range(1, len(stages)+1)] or len(stages) > 3:
        raise ValueError("Missing search stage")
    parts = []
    axes = len(item["scene"]["angles"])
    for key, stage in stages.items():
        if stage["masks"] != comb(axes, int(key)):
            raise ValueError("Wrong support count")
        if stage.get("stop") == "box_limit":
            if int(key) < result["lower"] or key != str(len(stages)):
                raise ValueError("Excluded an incomplete stage")
            continue
        if 2*(stage["position"]+stage["roots"]) != stage["visited"]+stage["masks"]:
            raise ValueError("Incomplete position cover")
        parts.extend([stage, *stage.get("repeated", [])])
    counts = record["audit"]
    for key, name in (("contact", "contacts"), ("blocked", "blocked")):
        if sum(s[key] for s in parts) != counts[name]:
            raise ValueError("Missing collision cross-check")
    if sum(s["position"] for s in stages.values())+sum(s["geometry"] for s in parts) != counts["positions"]:
        raise ValueError("Missing geometric cross-check")
    for k in range(1, result["lower"]):
        stage = stages[str(k)]
        closed = [stage]
        if k == 3:
            repeated = stage["repeated"]
            ids = {s["axis"] for s in repeated}
            if (len(ids) != len(repeated) or not ids <= set(range(1, axes+1))
                    or sum(s["roots"] for s in repeated) != 2*stages["2"]["roots"]):
                raise ValueError("Missing temporary-axis regions")
            closed += repeated
        if any(s["unresolved"] or s["roots"]+s["splits"] != s["geometry"]+s["contact"]+s["blocked"]
               for s in closed):
            raise ValueError("Open branch below claimed lower bound")


def witness(block, audit):
    """Return the best known (N, L) and its source, for traceability only."""
    hits = [(v["audit"]["commands"], v["audit"]["rotation_deg"], m, r["repeat"])
            for r in block for m, v in r["results"].items() if p.won(v)]
    v = audit["witness"]
    if v is not None:
        hits.append((len(v["path"]), v["audit"]["rotation_deg"], "offline", 0))
    best = min(hits, default=(None, None, None, None))
    if best[0] != audit["bounds"]["upper"]:
        raise ValueError("Unmatched feasible upper bound")
    return best


def trace(items, trials, audits):
    positions = [r for r in items if r["group"] == "position"]
    rounds = [[r for r in batch if r["group"] == "position"] for batch in trials]
    p.primary(rounds, audits)
    for item, a, *block in zip(positions, audits, *rounds, strict=True):
        if a["seed"] != item["seed"]:
            raise ValueError("Audit out of order")
        check_cover(item, a)
        _, rotation, method, repeat = witness(block, a)
        yield dict(seed=a["seed"], robot=a["robot"], **a["bounds"], witness_method=method,
                   witness_repeat=repeat, witness_rotation_deg=rotation, offline_ms=a["ms"],
                   **{k: v for k, v in a["audit"].items() if k != "seed"})


def calls(trials):
    """Long-format measurements with failures left in the denominator."""
    for batch in trials:
        for r in batch:
            for i, (method, v) in enumerate(r["results"].items(), 1):
                a = v.get("audit", {})
                yield dict(seed=r["seed"], robot=r["robot"], group=r["group"],
                           repeat=r["repeat"], slot=i, method=method, budget_ms=r["budget"],
                           status=v["status"], stop=v["stop"], elapsed_ms=v["ms"],
                           first_ms=v["first_ms"], best_ms=v.get("best_ms"), checks=v["checks"],
                           ik_attempts=v.get("attempts"), commands=a.get("commands"),
                           rotation_deg=a.get("rotation_deg"), error_mm=a.get("error_mm"))


def table(rows):
    out = StringIO()
    writer = csv.DictWriter(out, fieldnames=list(rows[0]), lineterminator="\n")
    writer.writeheader()
    writer.writerows(rows)
    return out.getvalue()


def read(root):
    with ZipFile(root/"logs.zip") as z:
        trials, audits, files = load(z)
    items = [json.loads(line) for line in files["scenes.jsonl"].splitlines()]
    return items, trials, audits


def replay(data, seed, method, repeat, view):
    from .replay189 import play
    items, trials, audits = data
    idx = next((i for i, r in enumerate(items) if r["seed"] == seed), None)
    if idx is None:
        raise ValueError("Unknown seed")
    if method == "offline":
        v = next((a["witness"] for a in audits if a["seed"] == seed), None)
    else:
        v = trials[repeat-1][idx]["results"].get(method)
    if not v or not p.won(v):
        raise ValueError("No archived solution for that query")
    event = dict(method=method, repeat=0 if method == "offline" else repeat, path=v["path"],
                 audit=v["audit"])
    play(items[idx], v["target"], event, view=view)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DATA)
    parser.add_argument("--seed", type=int)
    parser.add_argument("--method", default="sparse")
    parser.add_argument("--repeat", type=int, choices=p.REPEATS, default=1)
    parser.add_argument("--view", action="store_true")
    parser.add_argument("--csv", type=Path)
    parser.add_argument("--calls", type=Path)
    args = parser.parse_args()
    data = read(args.root)
    rows = list(trace(*data))
    print("Validated position covers:", len(rows))
    for path, entries in ((args.csv, rows), (args.calls, calls(data[1]))):
        if path:
            with path.open("x", encoding="utf8", newline="") as f:
                f.write(table(list(entries)))
    if args.seed is not None:
        replay(data, args.seed, args.method, args.repeat, args.view)
