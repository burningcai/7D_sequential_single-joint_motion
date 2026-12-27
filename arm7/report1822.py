"""Rebuild the two primary effects, paired comparisons and diagnostics from sealed logs."""
import argparse
from collections import Counter
import hashlib
import json
from math import isclose
from pathlib import Path
from zipfile import ZipFile, ZIP_DEFLATED

import numpy as np

from . import phase1821 as p
from .audit12 import write_json
from .optimize185 import cost, waypoints
from .phase1822 import check_history, schedule, settings
from .report1817 import matched
from .report1820 import savings

PAIRS = {"position": (("guard64", "sparse"), ("first64", "sparse"),
                      ("sparse_direct", "sparse"), ("first64", "guard64")),
         "blocked": (("refined", "anytime"), ("rrt_opt", "anytime"), ("anytime", "order"))}


def check_path(item, v):
    a, path = v["audit"], v["path"]
    start = np.array(item["scene"]["angles"])
    if (a["status"] != "pass" or not 0 <= a["error_mm"] <= 1.
            or not 1 <= a["commands"] == len(path) <= 32
            or any(not 1 <= j <= len(start) or not np.isfinite(x) for j, x in path)
            or not isclose(cost(start, path)[1], a["rotation_deg"], abs_tol=1e-7, rel_tol=0)
            or not np.allclose(waypoints(start, path)[-1], v["target"], atol=1e-8, rtol=0)):
        raise ValueError("Invalid path or audit")


def validate(items, trials, audits):
    for i, rows in zip(p.REPEATS, trials, strict=True):
        for item, row, order in zip(items, rows, schedule(items, i), strict=True):
            if (any(row[k] != item[k] for k in ("seed", "robot", "group"))
                    or row["repeat"] != i or row["budget"] != p.MS or tuple(row["results"]) != order):
                raise ValueError("Unpaired or reordered run")
            if item["group"] == "position":
                p.verify_position(item, row)
            for m, v in row["results"].items():
                if (not 0 <= v["ms"] < np.inf or v["checks"] < 0
                        or ("fixed_target" in item and v["target"] != item["fixed_target"])):
                    raise ValueError("Invalid measurement or fixed endpoint")
                if not p.won(v):
                    if ("path" in v or "audit" in v or v.get("first_ms") is not None
                            or v.get("best_ms") is not None):
                        raise ValueError("Inconsistent failure")
                    continue
                if not 0 <= v["first_ms"] <= v["best_ms"] <= min(p.MS, v["ms"]):
                    raise ValueError("Late accepted solution")
                check_path(item, v)
                if m in ("anytime", "order"):
                    d = int(np.count_nonzero(abs(np.array(item["scene"]["angles"])-v["target"]) > 1e-10))
                    if (not 0 <= v["min_extra"] <= v["extra"] == len(v["path"])-d <= 2
                            or not isclose(v["upper_deg"], v["audit"]["rotation_deg"], abs_tol=1e-7)):
                        raise ValueError("Invalid extra count or rotation")
    for item, audit in zip((r for r in items if r["group"] == "position"), audits, strict=True):
        if (audit["seed"] != item["seed"] or audit["robot"] != item["robot"]
                or not 0 <= audit["ms"] < np.inf or audit["audit"]["positions"] < 0):
            raise ValueError("Invalid offline pairing")
        if audit["witness"]:
            check_path(item, audit["witness"])


def load(source):
    def read(name):
        data = source.read(name) if isinstance(source, ZipFile) else (source/name).read_bytes()
        return data.replace(b"\r\n", b"\n")
    files = {"config.json": read("config.json")}
    cfg = json.loads(files["config.json"])
    expected = {"scenes.jsonl", "settings.json", "audit.jsonl", *(f"r{i}.jsonl" for i in p.REPEATS)}
    if cfg["settings"] != settings() or set(cfg["logs"]) != expected:
        raise ValueError("Incomplete or changed experiment")
    for name in expected:
        files[name] = read(name)
        if hashlib.sha256(files[name]).hexdigest() != cfg["logs"][name]:
            raise ValueError("Log fingerprint mismatch: "+name)
    if json.loads(files["settings.json"]) != cfg["settings"]:
        raise ValueError("Changed settings")
    def rows(name):
        return [json.loads(s) for s in files[name+".jsonl"].splitlines()]
    items = rows("scenes")
    p.check_scenes(items)
    if check_history(items) != cfg["history"]:
        raise ValueError("History mismatch")
    trials, audits = [rows(f"r{i}") for i in p.REPEATS], rows("audit")
    validate(items, trials, audits)
    return trials, audits, files


def stats(trials, group, rng):
    methods = p.METHODS[group]
    common = list(matched(trials, methods))
    flat = [r for batch in trials for r in batch]
    out = dict(n=len(trials[0]), common=len(common), methods={}, comparisons={})
    for j, m in enumerate(methods):
        values = [r["results"][m] for r in flat]
        errors = [v["audit"]["error_mm"] for v in values if p.won(v)]
        entry = dict(verified=[sum(p.won(r["results"][m]) for r in batch) for batch in trials],
                     failed_seeds=[[r["seed"] for r in batch if not p.won(r["results"][m])]
                                   for batch in trials],
                     mean_ms=float(np.mean([v["ms"] for v in values])),
                     max_ms=max(v["ms"] for v in values), late_exit=sum(v["ms"] > p.MS for v in values),
                     checks=float(np.mean([v["checks"] for v in values])),
                     error_mm=float(np.mean(errors)) if errors else None,
                     max_error_mm=max(errors, default=None))
        if group == "position":
            entry["attempts"] = float(np.mean([v["attempts"] for v in values]))
        if common:
            entry["common"] = dict(zip(("commands", "rotation_deg", "first_ms"),
                                       np.mean([x[j] for _, _, x in common], axis=0).tolist()))
        out["methods"][m] = entry
    for a, b in PAIRS[group]:
        effect = p.paired(trials, a, b, rng)
        changes = []
        for r in flat:
            x, y = (r["results"][m] for m in (a, b))
            if p.won(x) and p.won(y):
                dn = len(y["path"])-len(x["path"])
                dl = y["audit"]["rotation_deg"]-x["audit"]["rotation_deg"]
                changes.append((r["seed"], dn, dl))
        effect["commands_by_run"] = dict(fewer=sum(d < 0 for _, d, _ in changes),
            equal=sum(d == 0 for _, d, _ in changes), more=sum(d > 0 for _, d, _ in changes))
        effect["fewer_but_longer"] = sorted({s for s, n, l in changes if n < 0 and l > 1e-6})
        effect["only_ref"] = sorted({r["seed"] for r in flat
            if p.won(r["results"][a]) and not p.won(r["results"][b])})
        effect["only_alt"] = sorted({r["seed"] for r in flat
            if p.won(r["results"][b]) and not p.won(r["results"][a])})
        out["comparisons"][a+"_to_"+b] = effect
    if group == "blocked":
        double = {block[0]["seed"] for block in zip(*trials, strict=True)
                  if all(r["results"][m].get("extra") == 2 for r in block for m in ("anytime", "order"))}
        scenes = [dict(seed=s, robot=n, anytime=float(v[0, 1]), order=float(v[1, 1]),
                       saved_deg=float(v[0, 1]-v[1, 1]), double=s in double)
                  for n, s, v in matched(trials, ("anytime", "order"), equal=True)]
        out.update(equal=savings(scenes, rng), double=savings([r for r in scenes if r["double"]], rng),
                   scenes=sorted(scenes, key=lambda x: x["saved_deg"], reverse=True))
    return out


def bounds(trials, audits):
    result = p.primary(trials, audits)
    rows = [a["bounds"] for a in audits]
    def seeds(condition):
        return [a["seed"] for a in audits if condition(a["bounds"])]
    result.update(online_tight=sum(b["online_tight"] for b in rows),
                  geometric_online_tight=sum(b["geometric"] == b["online"] for b in rows),
                  exact=dict(Counter(str(b["lower"]) for b in rows if b["tight"])),
                  no_upper=seeds(lambda b: b["upper"] is None),
                  offline_only=seeds(lambda b: b["online"] is None and b["offline"] is not None),
                  shorter=seeds(lambda b: b["online"] is not None and b["upper"] < b["online"]),
                  open_gap=seeds(lambda b: b["upper"] is not None and not b["tight"]),
                  unresolved_three=seeds(lambda b: b["continuous"] < 4 and b["offline"] is None),
                  above_four=seeds(lambda b: b["lower"] == 4 and b["upper"] is not None and b["upper"] > 4),
                  ms_percentiles=np.percentile([a["ms"] for a in audits], [50, 95, 100]).tolist(),
                  checks={k: sum(a["audit"][k] for a in audits)
                          for k in ("positions", "contacts", "blocked", "permutations")})
    return result


def analyze(trials, audits):
    result = {}
    rng = np.random.default_rng(1822)
    for key in ("all", *p.ROBOTS):
        groups = {g: [[r for r in batch if r["group"] == g and (key == "all" or r["robot"] == key)]
                      for batch in trials] for g in p.COUNTS}
        proof = bounds(groups["position"], [a for a in audits if key == "all" or a["robot"] == key])
        result[key] = dict(offline=proof, **{g: stats(rows, g, rng) for g, rows in groups.items()})
    main = result["all"]["offline"]
    c1 = main["tight_gain_pp"]["ci95"][0] > 0
    cmds = main["sparse_vs_guard64"].get("commands")
    result["criteria"] = dict(c1=c1, c2=cmds["ci95"][1] < 0 if c1 and cmds else None)
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.input.is_dir():
        trials, audits, files = load(args.input)
    else:
        with ZipFile(args.input) as z:
            trials, audits, files = load(z)
    report = analyze(trials, audits)
    args.output.mkdir(parents=True, exist_ok=False)
    with ZipFile(args.output/"logs.zip", "x", ZIP_DEFLATED) as z:
        for name, data in sorted(files.items()):
            z.writestr(name, data)
    write_json(args.output/"summary.json", report)
    print(report["criteria"])
