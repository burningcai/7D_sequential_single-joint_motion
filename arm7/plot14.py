"""Export paired verified path measurements and plot matched travel distances."""
import argparse
import math
from pathlib import Path

from .audit12 import records, write_json


def measurements(rows):
    pairs = []
    for r in rows:
        results = r["results"]
        if all(results[k]["status"] == "verified" for k in ("any", "rrt")):
            row = dict(seed=r["seed"])
            for k in ("any", "rrt"):
                row[k] = {t: results[k]["audit"][t] for t in ("commands", "rotation_deg")}
            pairs.append(row)
    return sorted(pairs, key=lambda row: row["rrt"]["rotation_deg"])


def plot(pairs):
    if not pairs:
        raise ValueError("No matched solutions")
    limit = 200*math.ceil(max(p[k]["rotation_deg"] for p in pairs for k in ("any", "rrt"))/200)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 950 425">',
           '<rect width="950" height="425" rx="14" fill="#f7f9fc"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="15" fill="#182c45">']
    svg.append('<text x="32" y="40" font-size="22" font-weight="600">Total joint travel</text>')
    colors = dict(rrt="#bb5322", any="#007776")
    for k, x, label in [("rrt", 565, "RRT-Connect"), ("any", 729, "Mid-sequence search")]:
        svg.append(f'<circle cx="{x}" cy="35" r="5" fill="{colors[k]}"/>')
        svg.append(f'<text x="{x+12}" y="40">{label}</text>')
    for angle in range(0, limit+1, 200):
        y = 350-270*angle/limit
        svg.append(f'<text x="60" y="{y+5}" text-anchor="end">{angle}°</text>')
        svg.append(f'<path d="M72 {y} H915" stroke="#d3dfea"/>')
    for i, p in enumerate(pairs):
        x = 72+(i+.5)*843/len(pairs)
        points = {k: 350-270*p[k]["rotation_deg"]/limit for k in colors}
        svg.append(f'<g><title>Seed {p["seed"]}</title>')
        svg.append(f'<path d="M{x:.1f} {points["rrt"]:.1f} V{points["any"]:.1f}" stroke="#adbfce"/>')
        for k, y in points.items():
            svg.append(f'<circle cx="{x:.1f}" cy="{y:.1f}" r="3.5" fill="{colors[k]}"/>')
        svg.append('</g>')
    svg.append(f'<text x="485" y="395" text-anchor="middle">{len(pairs)} paired solutions, '
               'ordered by RRT-Connect travel</text>')
    return "\n".join([*svg, "</g></svg>"])+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    pairs = measurements(records(args.input))
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.with_suffix(".svg").write_text(plot(pairs), encoding="utf8")
    write_json(args.output.with_suffix(".json"), pairs)


if __name__ == "__main__":
    main()
