"""Post-hoc cross-checks only. No change to the timed benchmark."""
import argparse
from concurrent.futures import ProcessPoolExecutor
from itertools import combinations
from pathlib import Path

from .audit12 import records, write_json
from .audit175 import check_path
from .audit1812 import CrossCheck
from .cover1825 import MAX_BOXES, RADII, TYPES, inspect_roots, roots
from .native17 import native_model, replay
from .native_arc175 import NativeArc
from .phase1825 import ROOT, WORKERS
from .report1825 import read
from .sets175 import placed
from .triples1812 import Geometry, search


def cross(item):
    arm = placed(item["robot"], item["scene"])
    audit = CrossCheck(arm)
    result = search(NativeArc(arm), max_cells=3000, audit=audit)
    return dict(seed=item["seed"], lower=result["lower"],
                upper=len(result["path"]) if result["path"] else None, **audit.counts)


def extend(item, cap=3072):
    """Try the unresolved case with larger local caps, never as a benchmark win."""
    arm = placed(item["robot"], item["scene"])
    geo = Geometry(arm)
    arc = NativeArc(arm)
    result = dict(seed=item["seed"], method="memo", cap=cap, parts={})
    for shape in TYPES[-1]:
        d = len(shape.split("+"))
        masks = list(combinations(range(len(geo.start)), d))
        cover, _, _ = geo.cover(masks, radius=RADII[d-1], max_boxes=MAX_BOXES)
        if cover is None:
            result["parts"][shape] = dict(stopped=True)
            continue
        work = list(roots(geo, cover, shape))
        path, stats = inspect_roots(arc, geo, "memo", work, cap)
        result["parts"][shape] = stats
        if path:
            check = check_path(NativeArc(arm), path)
            if check["status"] != "free" or len(path) != 4:
                raise ValueError("Invalid diagnostic witness")
            audit = replay(native_model(item["robot"], item["scene"]), item["scene"],
                           dict(target=check["endpoint"], path=path))
            if audit["status"] != "pass":
                raise ValueError("Failed diagnostic replay")
            result.update(path=path, audit=audit)
            break
    return result


def audit(root):
    rows = read(root)
    scenes = records(root/"scenes.jsonl")
    with ProcessPoolExecutor(max_workers=WORKERS) as pool:
        checks = list(pool.map(cross, scenes))
    extensions = []
    for item, row, check in zip(scenes, rows, checks, strict=True):
        r = row["runs"][0]["memo"]
        if (check["seed"] != item["seed"] or
                (check["upper"] is not None and check["upper"] < r["lower"]) or
                (r["upper"] is not None and r["upper"] < check["lower"])):
            raise ValueError("Contradictory lower and upper bounds")
        if not r["upper"]:
            extensions.append(extend(item))
    return dict(cross_checks=checks, diagnostic=extensions)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    if args.output.exists():
        p.error("Use a new file")
    result = audit(args.input)
    write_json(args.output, result)
    print(len(result["cross_checks"]), "checks", result["diagnostic"])
