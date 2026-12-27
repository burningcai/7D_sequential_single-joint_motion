"""Replay one recorded decision without changing its wall-clock search history."""
import argparse
import json
from zipfile import ZipFile

from .phase1814 import CLOCK, DATA, METHODS, REPEATS
from .replay1813 import replay
from .report1814 import read
from .timing1813 import envelope


def select(seed, method, repeat):
    for followup in (False, True):
        folder = DATA/"guard" if followup else DATA
        with ZipFile(folder/"logs.zip") as z:
            cohorts, _ = read(z, followup)
        for cohort in cohorts.values():
            for item, rows in cohort:
                if item["seed"] != seed:
                    continue
                row = rows[REPEATS.index(repeat)]
                result = row["results"].get(method)
                if result is None or result["path"] is None:
                    raise ValueError("Method not run or no verified path for this trial")
                return item, result
    raise ValueError("Unknown development seed")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--seed", type=int, required=True)
    p.add_argument("--method", choices=(*METHODS, "guard"), default="adaptive")
    p.add_argument("--repeat", type=int, choices=REPEATS, default=1)
    p.add_argument("--view", action="store_true")
    args = p.parse_args()
    try:
        item, result = select(args.seed, args.method, args.repeat)
    except ValueError as exc:
        p.error(str(exc))
    plans = [dict(source=args.method, **result)]
    row = dict(seed=args.seed, robot=item["robot"], frontier=plans, envelope=envelope(plans))
    print(json.dumps(replay((None, item), row, CLOCK, "time", args.view)))
