"""Replay archived Phase 18.10 paths with the correct per-event IK endpoint."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from zipfile import ZipFile

from .phase1810 import DATA, METHODS, REPEATS, WORKERS, NativeArc, native_model, placed, validate
from .replay189 import play
from .report1810 import read, won


def select(seed, method, repeat=1, at="best"):
    if repeat not in REPEATS or at not in ("first", "best"):
        raise ValueError("Invalid repetition or event")
    for folder in (DATA/"followup", DATA):
        with ZipFile(folder/"logs.zip") as z:
            scenes, trials, _ = read(z)
        for group, items in scenes.items():
            for item, row in zip(items, trials[group][repeat-1], strict=True):
                if seed != item["seed"]:
                    continue
                r = row["results"].get(method)
                if r is None or not won(r):
                    raise ValueError("No verified plan for this method, scene and repetition")
                e = r["first"] if at == "first" else r
                event = dict(method=method, repeat=repeat, at=at, target=e["target"],
                             ms=r["first_ms"] if at == "first" else r["best_ms"],
                             attempt=e["attempt"], stage=e["stage"], extra=e["extra"],
                             path=e["path"], audit=e["audit"])
                return item, e["target"], event
    raise ValueError("Unknown scene")


def audit_scene(args):
    item, rows = args
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    arc = NativeArc(arm)
    model = native_model(item["robot"], item["scene"])
    checked = {}
    for row in rows:
        for m, result in row["results"].items():
            if not won(result):
                continue
            for event in (result["first"], result):
                key = tuple(map(tuple, event["path"]))
                if key not in checked:
                    audit = validate(item, m, arc, model, dict(target=event["target"]), event["path"])
                    checked[key] = audit["audit"]
                if abs(event["audit"]["error_mm"]-checked[key]["error_mm"]) > 1e-6:
                    raise ValueError("Replay disagrees with saved error")
    return len(checked)


def audit_all():
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        for folder in (DATA, DATA/"followup"):
            with ZipFile(folder/"logs.zip") as z:
                scenes, trials, _ = read(z)
            for group, items in scenes.items():
                tasks = zip(items, zip(*trials[group], strict=True), strict=True)
                print(group, sum(pool.map(audit_scene, tasks)), "distinct paths verified", flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    mode = p.add_mutually_exclusive_group(required=True)
    mode.add_argument("--seed", type=int)
    mode.add_argument("--audit", action="store_true")
    p.add_argument("--method", choices=(*METHODS, "guard64"), default="guard64")
    p.add_argument("--repeat", type=int, choices=REPEATS, default=1)
    p.add_argument("--at", choices=("first", "best"), default="best")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    if args.audit:
        audit_all()
        raise SystemExit
    try:
        case = select(args.seed, args.method, args.repeat, args.at)
    except ValueError as exc:
        p.error(str(exc))
    play(*case, view=args.view)
