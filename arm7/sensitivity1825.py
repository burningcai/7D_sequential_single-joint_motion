"""Post-hoc position-budget sensitivity, separate from the main paired study."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

from .ablate1825 import run_search
from .audit12 import records, freeze
from .audit175 import check_path
from .cover1825 import MAX_BOXES
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .results1825 import load
from .sets175 import placed
from .study1825 import ROOT, OUT

LIMIT = MAX_BOXES*4


def rerun(item):
    arm = placed(item["robot"], item["scene"])
    results = {}
    for variant in ("full", "generic_bb"):
        result = run_search(arm, variant, limit=LIMIT)
        if len(result["stages"]) != 4 or result["lower"] < 4:
            raise ValueError("Unexpected earlier layer change")
        if result["path"]:
            arc = check_path(NativeArc(arm), result["path"])
            if arc["status"] != "free":
                raise ValueError("Failed continuous replay")
            audit = replay(native_model(item["robot"], item["scene"]), item["scene"],
                           dict(target=arc["endpoint"], path=result["path"]))
            if audit["status"] != "pass":
                raise ValueError("Failed dense replay")
            result["audit"] = audit
        for stage in result["stages"]:
            del stage["ms"]
        results[variant] = result
    if max(v["lower"] for v in results.values()) > min(
            (v["upper"] for v in results.values() if v["path"]), default=float("inf")):
        raise ValueError("Inconsistent results")
    return dict(seed=item["seed"], limit=LIMIT, results=results)


def run(root, output):
    old = load(root)
    scenes = [scene for scene, row in zip(records(ROOT/"scenes.jsonl"), old, strict=True)
              if len(row["runs"][0]["full"]["stages"]) == 4]
    with ProcessPoolExecutor(max_workers=2) as pool:
        rows = list(pool.map(rerun, scenes))
    freeze(output, rows)
    for variant in ("full", "generic_bb"):
        print(variant, sum(bool(r["results"][variant]["path"]) for r in rows), "/", len(rows))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    run(args.input, args.output)
