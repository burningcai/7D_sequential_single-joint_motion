"""Execute the frozen Phase 18.21 comparison, checkpointing complete paired jobs."""
import argparse
from concurrent.futures import ProcessPoolExecutor
import hashlib
import json
from pathlib import Path
from time import perf_counter
from zipfile import ZipFile

from . import phase1821 as p
from .audit12 import freeze, records, write_json


def settings():
    return dict(lock=p.verify(), code={name: p.fingerprint(Path("arm7")/(name+".py"))
                                     for name in ("phase1822", "report1822", "report1820")})


def previous():
    rows = []
    for path in (Path("examples/phase17/dev.jsonl"), p.phase1811.SOURCE, p.phase1816.FRESH):
        rows.extend(records(path))
    for phase in ("1810", "1810/followup", "1811", "1814/guard", "1820"):
        with ZipFile(f"examples/phase{phase}/logs.zip") as archive:
            name = "fresh.jsonl" if phase.startswith(("1810", "1811")) else "scenes.jsonl"
            rows.extend(json.loads(line) for line in archive.read(name).splitlines())
    return rows


def check_history(items):
    old = previous()
    seeds = {r["seed"] for r in old}
    layouts = {json.dumps(r["scene"], sort_keys=True) for r in old}
    if (max(seeds) >= p.BASE or any(r["seed"] in seeds or
            json.dumps(r["scene"], sort_keys=True) in layouts for r in items)):
        raise ValueError("Historical overlap")
    return dict(previous=len(old), unique_seeds=len(seeds), max_seed=max(seeds),
                unique_layouts=len(layouts))


def schedule(items, repeat):
    streams = {(n, g): iter(p.orders(n, g, repeat)) for n in p.ROBOTS for g in p.COUNTS}
    for item in items:
        yield next(streams[item["robot"], item["group"]])


def guard(root, cfg):
    if cfg["settings"] != settings() or any(p.fingerprint(root/f) != h for f, h in cfg["logs"].items()):
        raise ValueError("Configuration or data changed during evaluation")


def checkpoint(path, tag, args):
    row = p.offline_check(*args) if tag == "audit" else p.trial(*args)
    data = json.dumps(row, allow_nan=False, separators=(",", ":")).encode()
    tmp = path.with_suffix(".partial")
    tmp.write_bytes(data)
    tmp.rename(path.with_suffix("."+hashlib.sha256(data).hexdigest()+".json"))
    return row["seed"]


def read_job(path):
    files = list(path.parent.glob(path.name+".*.json"))
    if not files:
        return None
    if len(files) != 1 or p.fingerprint(files[0]) != files[0].name.split(".")[1]:
        raise ValueError(f"Corrupt checkpoint {path}")
    row = json.loads(files[0].read_bytes())
    if str(row["seed"]) != path.name:
        raise ValueError("Unmatched checkpoint")
    return row


def stage(pool, root, cfg, tag, tasks):
    folder = root/tag
    folder.mkdir(exist_ok=True)
    jobs = [(folder/str(args[0]["seed"]), args) for args in tasks]
    pending = [(path, args) for path, args in jobs if read_job(path) is None]
    start = perf_counter()
    # Stop dispatching new work on an exception and keep completed checkpoints.
    for offset in range(0, len(pending), 48):
        futures = [pool.submit(checkpoint, path, tag, args)
                   for path, args in pending[offset:offset+48]]
        for future in futures:
            future.result()
        print(tag, len(jobs)-len(pending)+offset+len(futures), "/", len(jobs),
              round(perf_counter()-start, 1), "s", flush=True)
    rows = [read_job(path) for path, _ in jobs]
    name = tag+".jsonl"
    if (root/name).exists():
        if records(root/name) != rows:
            raise ValueError("Checkpoint mismatch")
    else:
        freeze(root/name, rows)
    cfg["logs"][name] = p.fingerprint(root/name)
    guard(root, cfg)
    write_json(root/"config.json", cfg)
    return rows


def run(root, resume=False):
    with ProcessPoolExecutor(max_workers=p.WORKERS) as pool:
        if resume:
            cfg = json.loads((root/"config.json").read_bytes())
            guard(root, cfg)
            items = records(root/"scenes.jsonl")
        else:
            root.mkdir(parents=True, exist_ok=False)
            setup = settings()
            write_json(root/"settings.json", setup)
            tasks = [pool.submit(p.cohort, n, g) for n in p.ROBOTS for g in p.COUNTS]
            items = [item for job in tasks for item in job.result()]
            p.check_scenes(items)
            history = check_history(items)
            freeze(root/"scenes.jsonl", items)
            cfg = dict(settings=setup, history=history, logs={
                file: p.fingerprint(root/file) for file in ("settings.json", "scenes.jsonl")})
            write_json(root/"config.json", cfg)
        p.check_scenes(items)
        if cfg["history"] != check_history(items):
            raise ValueError("Changed development inventory")
        guard(root, cfg)
        print("Frozen", len(items), cfg["history"], flush=True)
        rounds = []
        for repeat in p.REPEATS:
            jobs = [(r, repeat, order) for r, order in zip(items, schedule(items, repeat), strict=True)]
            rows = stage(pool, root, cfg, f"r{repeat}", jobs)
            rounds.append(rows)
        jobs = [(item, rows) for item, *rows in zip(items, *rounds, strict=True)
                if item["group"] == "position"]
        stage(pool, root, cfg, "audit", jobs)
        guard(root, cfg)
        print("Complete", flush=True)


def development():
    """Preflight the runner and analysis on six known development scenes."""
    from .report1822 import analyze, validate
    data = p.phase1811.dev()+[r for g, r in p.phase1819.cases(p.MS) if g == "original"]
    items = [next(r for r in data if r["robot"] == n and r["group"] == g)
             for n in p.ROBOTS for g in p.COUNTS]
    trials = [[p.trial(item, i, order) for item, order in zip(items, schedule(items, i))]
              for i in p.REPEATS]
    trials = json.loads(json.dumps(trials, allow_nan=False))
    audits = [p.offline_check(item, block) for item, *block in zip(items, *trials)
              if item["group"] == "position"]
    validate(items, trials, audits)
    result = analyze(trials, audits)
    json.dumps(result, allow_nan=False)
    print("Preflight OK", len(items), "development cases", len(previous()), "historical rows")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group(required=True)
    mode.add_argument("--development", action="store_true")
    mode.add_argument("--output", type=Path)
    mode.add_argument("--resume", type=Path)
    args = parser.parse_args()
    if args.development:
        development()
    else:
        run(args.output or args.resume, resume=args.resume is not None)
