"""Frozen task definitions, method dispatch and evidence checks for the paper."""
import argparse
import hashlib
import json
from pathlib import Path
import platform

import mujoco
import numpy as np

from . import phase1811, phase1812, phase1816, phase1819
from .audit12 import fingerprint, write_json
from .audit1812 import audit_one
from .multi1810 import LIMIT, SLICE_MS
from .native17 import STEP
from .report18 import DRAWS, bootstrap, paired, won
from .report1811 import verify as verify_position
from .sets175 import ROBOTS, generate
from .sparse1811 import TOLERANCE, PAD

ROOT = Path("examples/phase1821")
LOCK = ROOT/"lock.json"
PROTOCOL = Path("docs/phase1821.md")
BASE = 37000000
COUNTS = {"position": 128, "blocked": 64}
METHODS = {"position": tuple(phase1811.METHODS),
           "blocked": ("anytime", "order", "refined", "rrt_opt")}
MS, REPEATS, WORKERS = 200, (1, 2, 3), 4
MODULES = (*phase1816.CODE, "phase1817", "phase1819", "schedule1819", "audit12",
           "phase18", "scene", "sets17", "sets175", "robots17", "ik", "multi1810",
           "phase1810", "phase1811", "sparse1811", "phase1812", "triples1812",
           "audit1812", "report18", "report1810", "report1811", "report1817",
           "arc", "history", "env", "phase13", "phase14", "phase185", "phase186", "phase189",
           "__init__", "phase1821")


def spec():
    return dict(version=1, robots=list(ROBOTS), base=BASE, counts_per_robot=COUNTS,
                methods={g: list(ms) for g, ms in METHODS.items()}, repeats=list(REPEATS),
                workers=WORKERS, budget_ms=MS, max_commands=32, tolerance_m=TOLERANCE,
                replay_deg=STEP, guard_m=PAD, ik_limit=LIMIT, slice_ms=SLICE_MS,
                offline=phase1812.BUDGET, draws=DRAWS, bootstrap_seed=1821,
                primary=["tight_gain_pp", "sparse_minus_guard64_commands"],
                primary_group="position", fixed_reference="anytime", fixed_variant="order")


def snapshot():
    paths = [PROTOCOL, Path("uv.lock"), Path("pyproject.toml")]
    paths += [Path("arm7")/(m+".py") for m in MODULES]
    paths += sorted(p for p in Path("arm7/models17").rglob("*") if p.suffix in (".xml", ".obj", ".stl"))
    hashes = {p.as_posix(): (hashlib.sha256(p.read_bytes()).hexdigest()
                             if p.suffix == ".stl" else fingerprint(p)) for p in paths}
    return dict(settings=spec(), files=hashes,
                environment=dict(python=platform.python_version(), mujoco=mujoco.__version__,
                                 numpy=np.__version__))


def verify(lock=LOCK):
    expected = json.loads(lock.read_text(encoding="utf8"))
    actual = snapshot()
    if actual != expected:
        changed = [k for k in ("settings", "environment") if actual[k] != expected.get(k)]
        files = expected.get("files", {})
        changed.extend(sorted(k for k in files.keys() | actual["files"].keys()
                              if files.get(k) != actual["files"].get(k)))
        raise ValueError("Frozen configuration changed: "+", ".join(changed))
    return fingerprint(lock)


def first_seed(robot, group):
    return BASE+100000*list(ROBOTS).index(robot)+50000*list(COUNTS).index(group)


def cohort(robot, group):
    """For 18.22 only. Smoke tests never call the generator."""
    verify()
    return generate(robot, group, COUNTS[group], base=BASE)


def check_scenes(items):
    """Require the frozen cohort order, one unique scene and seed per task."""
    if len(items) != sum(COUNTS.values())*len(ROBOTS):
        raise ValueError("Incomplete cohort")
    seen = set()
    rows = iter(items)
    for robot in ROBOTS:
        for group, count in COUNTS.items():
            first = first_seed(robot, group)
            prev = first-1
            for i in range(count):
                row = next(rows)
                scene = row["scene"]
                key = json.dumps(scene, sort_keys=True, allow_nan=False)
                if (row["robot"] != robot or row["group"] != group or key in seen
                        or not prev < row["seed"] < first+50000
                        or len(scene["obstacles"]) != 4
                        or (group == "position" and (row["seed"] != first+i or "fixed_target" in row))
                        or (group == "blocked" and len(row.get("fixed_target", [])) != len(scene["angles"]))):
                    raise ValueError("Overlapping or inconsistent scene")
                prev = row["seed"]
                seen.add(key)


def orders(robot, group, repeat):
    """Each method occupies each position equally often within robot and round."""
    if repeat not in REPEATS:
        raise ValueError("Unknown repeat")
    methods = METHODS[group]
    rng = np.random.default_rng([1821, first_seed(robot, group), repeat])
    out = []
    for _ in range(COUNTS[group]//len(methods)):
        base = tuple(methods[i] for i in rng.permutation(len(methods)))
        out.extend(base[i:]+base[:i] for i in range(len(methods)))
    rng.shuffle(out)
    return out


def trial(item, repeat, order):
    """Execute the supplied balanced order, including independent post-checks."""
    group = item["group"]
    if (repeat not in REPEATS or sorted(order) != sorted(METHODS[group])
            or ("fixed_target" in item) != (group == "blocked")):
        raise ValueError("Invalid schedule or task")
    seed = item["seed"]
    target = item.get("fixed_target")
    arm = phase1819.placed(item["robot"], item["scene"], target)
    independent = phase1819.native_model(item["robot"], item["scene"])
    row = dict(seed=seed, robot=item["robot"], group=group, repeat=repeat, budget=MS, results={})
    if group == "position":
        raw = {m: phase1811.plan(phase1819.CachedArc(arm), seed, method=m, ms=MS) for m in order}
        lower, masks = phase1811.small_supports(arm)
        row.update(lower=lower, possible_small_masks=[[int(j)+1 for j in mask] for mask in masks])
        for m, result in raw.items():
            row["results"][m] = phase1811.summarize_query(
                item, result, phase1819.NativeArc(arm), independent, {})
        # Reuse the archived JSON schema checks (e.g. tuple-to-list conversion).
        row = json.loads(json.dumps(row, allow_nan=False))
        verify_position(item, row)
    else:
        rng_seed = seed+repeat*100000000
        for m in order:
            arc = phase1819.CachedArc(arm)
            if m == "rrt_opt":
                result, path = phase1816.baseline(arc, target, m, rng_seed, MS)
            else:
                result, path = phase1819.solve(m, arc, target, rng_seed, MS)
            result.update(target=target, status="no_plan")
            if path is not None:
                if not 0 <= result["first_ms"] <= result["best_ms"] <= min(MS, result["ms"]):
                    raise ValueError("Late fixed-endpoint solution")
                phase1819.validate(item, m, phase1819.NativeArc(arm), independent, result, path)
            row["results"][m] = result
    return row


def evidence(geometric, continuous, online, offline):
    """Hold the feasible witness pool fixed when measuring new lower bounds."""
    if not (1 <= geometric <= 3 and 1 <= continuous <= 4):
        raise ValueError("Invalid lower bound")
    if ((online is not None and not 1 <= online <= 32)
            or (offline is not None and not 1 <= offline <= 3)):
        raise ValueError("Invalid upper bound")
    candidates = [n for n in (online, offline) if n is not None]
    upper = min(candidates, default=None)
    lower = max(geometric, continuous)
    if upper is not None and upper < lower:
        raise ValueError("Bound excludes a verified path")
    return dict(geometric=geometric, continuous=continuous, lower=lower, upper=upper,
                online=online, offline=offline, geometric_tight=geometric == upper,
                tight=lower == upper, online_tight=lower == online)


def offline_check(item, rows):
    """Offline recomputation cannot feed an online planner or select a test case."""
    if (item["group"] != "position" or tuple(r["repeat"] for r in rows) != REPEATS
            or len({r["lower"] for r in rows}) != 1):
        raise ValueError("Expected three matched position rounds")
    for row in rows:
        verify_position(item, row)
    online = min((len(v["path"]) for r in rows for v in r["results"].values() if won(v)),
                 default=None)
    geom = rows[0]["lower"]
    task = ("position", item, None, None, geom)
    record = phase1812.solve(task)
    audit = audit_one((task, json.loads(json.dumps(record, allow_nan=False))))
    result = evidence(geom, record["search"]["lower"], online, record["upper"])
    return dict(seed=item["seed"], robot=item["robot"], bounds=result, audit=audit,
                search=record["search"], witness=record["witness"], ms=record["ms"])


def primary(trials, audits):
    """Paired scene-level effects. Positive coverage gain, negative command delta."""
    if len(trials) != len(REPEATS) or not audits:
        raise ValueError("Missing rounds or audits")
    if any(r["robot"] not in ROBOTS for r in audits):
        raise ValueError("Unknown robot")
    if len({r["seed"] for r in audits}) != len(audits):
        raise ValueError("Repeated audit")
    gains, names = [], []
    for audited, *block in zip(audits, *trials, strict=True):
        key = audited["seed"], audited["robot"]
        if any((r["seed"], r["robot"]) != key or r["group"] != "position"
               or r["repeat"] != i or r["budget"] != MS
               or set(r["results"]) != set(METHODS["position"])
               for i, r in zip(REPEATS, block, strict=True)):
            raise ValueError("Unpaired evidence")
        b = audited["bounds"]
        online = min((len(v["path"]) for r in block for v in r["results"].values()
                      if won(v)), default=None)
        witness = audited["witness"]
        if witness is not None and (not won(witness) or witness["audit"]["status"] != "pass"):
            raise ValueError("Unverified offline witness")
        expected = evidence(block[0]["lower"], audited["search"]["lower"], online,
                            len(witness["path"]) if witness else None)
        if (b != expected or audited["audit"]["seed"] != audited["seed"]
                or any(r["lower"] != b["geometric"] for r in block)):
            raise ValueError("Inconsistent evidence")
        names.append(audited["robot"])
        gains.append(100*(b["tight"]-b["geometric_tight"]))
    rng = np.random.default_rng(1821)
    return dict(n=len(names), tight=sum(r["bounds"]["tight"] for r in audits),
                geometric_tight=sum(r["bounds"]["geometric_tight"] for r in audits),
                tight_gain_pp=dict(delta=float(np.mean(gains)),
                                   ci95=bootstrap(np.array(gains)[:, None], names, rng)[0]),
                sparse_vs_guard64=paired(trials, "guard64", "sparse", rng))


def smoke():
    """Use observed development scenes only. No test-set generation."""
    positions = phase1811.dev()
    blocked = [r for group, r in phase1819.cases(MS) if group == "original"]
    for robot in ROBOTS:
        for group, data in (("position", positions), ("blocked", blocked)):
            item = next(r for r in data if r["robot"] == robot)
            rounds = REPEATS if group == "position" else (1,)
            rows = [trial(item, i, orders(robot, group, i)[0]) for i in rounds]
            entry = dict(seed=item["seed"], robot=robot, group=group, rounds=len(rows),
                         verified={m: sum(won(r["results"][m]) for r in rows) for m in METHODS[group]})
            if group == "position":
                proof = offline_check(item, rows)
                primary([[r] for r in rows], [proof])
                entry.update(bounds=proof["bounds"], audit=proof["audit"])
            yield entry


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    modes = p.add_mutually_exclusive_group()
    modes.add_argument("--freeze", type=Path, help="Write a new lock without overwriting any file")
    modes.add_argument("--smoke", type=Path, help="Check lock and exercise development scenes only")
    args = p.parse_args()
    if args.freeze:
        args.freeze.parent.mkdir(parents=True, exist_ok=True)
        with args.freeze.open("x", encoding="utf8", newline="\n") as f:
            json.dump(snapshot(), f, indent=2, allow_nan=False)
            f.write("\n")
        print(verify(args.freeze))
    else:
        digest = verify()
        print("Verified", digest)
        if args.smoke:
            if args.smoke.exists():
                p.error("Use a new smoke report path")
            rows = list(smoke())
            if verify() != digest:
                raise ValueError("Lock changed during smoke check")
            args.smoke.parent.mkdir(parents=True, exist_ok=True)
            write_json(args.smoke, dict(lock=digest, development=rows))
            print("Development cases:", len(rows))
