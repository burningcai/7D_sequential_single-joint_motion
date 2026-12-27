"""Replay a saved first solution or checkpoint without rerunning the timed planner."""
import argparse
import json
from zipfile import ZipFile

from .report189 import DATA, SOURCE, TIMES, NativeArc, native_model, placed, read_runs, records, validate


def select(seed, at):
    with ZipFile(DATA/"logs.zip") as z:
        _, rows, _ = read_runs(z)
    for item, row in zip(records(SOURCE), rows, strict=True):
        if seed == row["seed"]:
            result = row["results"]["anytime"]
            event = result["first"] if at == "first" else result["checkpoints"][str(at)]
            if event is None:
                raise ValueError("No path available at the requested checkpoint")
            return item, result["target"], event
    raise ValueError("Unknown development seed")


def play(item, target, event, view=False):
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    check = validate(item, "anytime", NativeArc(arm), native_model(item["robot"], item["scene"]),
                     dict(target=target), event["path"])
    print(json.dumps(dict(seed=item["seed"], robot=item["robot"], **event),
                     allow_nan=False, indent=2), flush=True)
    if view:
        from .demo import playback
        for g, body in enumerate(arm.model.geom_bodyid):
            arm.model.geom_group[g] = 0
            if arm.model.body(body).name.startswith("obstacle"):
                arm.model.geom_rgba[g] = (.95, .26, .14, .8)
            elif body:
                arm.model.geom_rgba[g] = (.35, .64, .85, 1.) if body % 2 else (.82, .9, .95, 1.)
        with playback(arm, True, mark_goal=True) as frame:
            arm.execute(check["path"], frame)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--at", choices=["first", *map(str, TIMES)], default="200")
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    try:
        case = select(args.seed, args.at)
    except ValueError as e:
        p.error(str(e))
    play(*case, view=args.view)
