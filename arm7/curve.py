"""Export a light-weight training curve from the PPO JSONL log."""
import argparse
import json
from pathlib import Path


def export_curve(log, destination, window=10):
    rows = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
    series = [("success", "成功", "#00796B"), ("collision", "碰撞", "#C44228"),
              ("timeout", "超时", "#6255AB")]
    total = rows[-1]["steps_total"]
    data = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 398" '
            'width="960" height="398" font-family="Segoe UI,Microsoft YaHei,sans-serif" '
            'font-size="14" fill="#33475b">',
            '<rect width="960" height="398" fill="#f7f9fc"/>',
            '<text x="35" y="40" font-size="21" font-weight="bold">PPO 训练回合结果</text>',
            f'<text x="35" y="66">训练时关闭预检 · 最近 {window} 轮更新内完成的回合</text>']
    for i in range(5):
        y = 330 - 58 * i
        x = 88 + 204 * i
        data.extend([f'<path d="M88 {y}H904" stroke="#dbe3eb"/>',
                     f'<text x="77" y="{y+5}" text-anchor="end">{i*25}%</text>',
                     f'<text x="{x}" y="354" text-anchor="middle">{round(total*i/4):,}</text>'])
    data.append('<text x="496" y="383" text-anchor="middle">累计环境步数</text>')
    for prior, row in zip(rows, rows[1:]):
        if row.get("curriculum") != prior.get("curriculum") and "curriculum" in row:
            x = 88 + 816 * prior["steps_total"] / total
            data += [f'<path d="M{x:.1f} 96V330" stroke="#536880" stroke-dasharray="5 4"/>',
                     f'<text x="{x:.1f}" y="89" text-anchor="middle">第 {row["update"]} 轮'
                     f' · 切换至第 {row["curriculum"]} 档</text>']
    for j, (key, label, color) in enumerate(series):
        points = []
        for i, row in enumerate(rows):
            recent = rows[max(0, i+1-window):i+1]
            count = sum(r["episodes"] for r in recent)
            if count:
                rate = sum(r.get(key, 0) * r["episodes"] for r in recent) / count
                points.append(f'{88 + 816 * row["steps_total"] / total:.1f},{330 - rate*232:.1f}')
        x = 625 + j * 102
        coords = " ".join(points)
        data.extend([f'<path d="M{x} 46h24" stroke="{color}" stroke-width="4"/>',
                     f'<text x="{x+32}" y="51">{label}</text>',
                     f'<polyline points="{coords}" stroke="{color}" stroke-width="2.5" '
                     'stroke-linejoin="round" fill="none"/>'])
    destination.write_text("\n".join(data + ["</svg>"]), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    args = parser.parse_args()
    export_curve(args.run / "history.jsonl", args.run / "training.svg")
