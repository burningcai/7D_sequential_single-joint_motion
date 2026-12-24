"""Consolidate three training logs and disjoint Phase 11 evaluations."""
import argparse
import json
from pathlib import Path

from .eval_ik import summarize
from .train import save


def learning(path):
    rows = [json.loads(x) for x in path.read_text().splitlines()]
    curve = []
    for end in range(10, len(rows)+1):
        group = rows[end-10:end]
        count = sum(r["episodes"] for r in group)
        if count:
            rate = sum(r["episodes"]*r.get("success", 0.) for r in group)/count
            curve.append([group[-1]["steps_total"], rate])
    return dict(episodes=rows[-1]["episodes_total"], window=10, curve=curve,
                first_50_steps=next((s for s, v in curve if v >= .5), None))


def draw(series, destination):
    total = max(s["curve"][-1][0] for s in series.values())
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 424" '
           'font-family="Segoe UI, Microsoft YaHei, sans-serif" font-size="14" fill="#33475b">',
           '<rect width="960" height="424" fill="#f7f9fc"/>',
           '<text x="40" y="39" font-size="21" font-weight="bold">Phase 11 · 1 mm 到达率</text>',
           '<text x="40" y="65">训练时无预检，按最近 10 轮结束的回合统计</text>']
    for i in range(5):
        y, x = 352-64*i, 80+204*i
        svg += [f'<path d="M80 {y}H896" stroke="#cfdae6"/>',
                f'<text x="68" y="{y+5}" text-anchor="end">{25*i}%</text>',
                f'<text x="{x}" y="376" text-anchor="middle">{total*i//4:,}</text>']
    svg.append('<text x="488" y="407" text-anchor="middle">累计环境步数</text>')
    for i, (key, label, color) in enumerate([("guided", "IK 引导", "#00786c"),
                                           ("blind", "屏蔽 IK 特征", "#6052bd"),
                                           ("control", "无 IK", "#be452b")]):
        x = 492+i*144
        points = " ".join(f"{80+816*s/total:.1f},{352-256*v:.1f}" for s,v in series[key]["curve"])
        svg += [f'<path d="M{x} 48h22" stroke="{color}" stroke-width="4"/>',
                f'<text x="{x+30}" y="53">{label}</text>',
                f'<polyline points="{points}" fill="none" stroke="{color}" stroke-width="3" '
                'stroke-linejoin="round"/>']
    destination.write_text("\n".join(svg+["</svg>"]), encoding="utf-8")


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    series = {k: learning(args.root/k/"history.jsonl") for k in ("guided", "blind", "control")}
    seeds, modes = set(), {}
    for folder in ("retest", "holdout"):
        with (args.root/folder/"episodes.jsonl").open() as log:
            for line in log:
                group = json.loads(line)
                if group["seed"] in seeds:
                    raise ValueError("Overlapping evaluation cohorts")
                seeds.add(group["seed"])
                for name, row in group["results"].items():
                    modes.setdefault(name, []).append(row)
    if not modes or any(len(rows) != len(seeds) for rows in modes.values()):
        raise ValueError("Incomplete paired evaluation")
    args.output.mkdir(parents=True, exist_ok=True)
    save(args.output/"summary.json", dict(count=len(seeds), training=series,
         modes={k: summarize(v) for k, v in modes.items()}))
    draw(series, args.output/"learning.svg")


if __name__ == "__main__":
    main()
