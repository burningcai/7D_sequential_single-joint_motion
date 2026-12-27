"""Command minimality and the angular cost of removing one command."""
import argparse
import json
from pathlib import Path

from .audit12 import records
from .phase1812 import DATA


def figure():
    result = json.loads((DATA/"summary.json").read_text(encoding="utf8"))
    costs = sorted(records(DATA/"travel.jsonl"), key=lambda r: r["upper_deg"]-r["previous_deg"])
    ink, muted, gray, teal, amber = "#123044", "#496274", "#dce7ee", "#007762", "#b45019"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 474" role="img">',
           '<title>Minimum command count and change in joint travel</title>',
           '<rect width="1140" height="474" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, s, size=15, weight=400, color=ink, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{s}</text>')

    def bar(x, y, w, h, c):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{c}"/>')

    label(32, 38, "When does one fewer command mean more motion?", 25, 650)
    label(32, 66, "Offline verification    /    384 development tasks    /    1 mm Cartesian tolerance", color=muted)
    bar(32, 84, 1076, 1, gray)
    label(32, 120, "A    Minimum command count established", 18, 650)
    for i, key in enumerate(("before", "tight")):
        y = 158+i*66
        n, total = result["all"][key], result["all"]["n"]
        label(32, y, ("Phase 18.11", "Phase 18.12")[i], 16, 650)
        label(472, y, f"{n} / {total}", 16, 650, ink, "end")
        bar(32, y+10, 440, 17, gray)
        bar(32, y+10, 440*n/total, 17, ("#5a83a4", teal)[i])
    summary = result["all"]
    label(32, 306, f'{summary["four"]} tasks previously used four commands', 17, 650)
    label(32, 342, f'{summary["shorter"]}   Shorter path found with three commands', 16, 600, teal)
    label(32, 375, f'{summary["four_tight"]}   Four commands confirmed necessary', 16, 600)
    bar(503, 102, 1, 305, gray)
    label(532, 120, "B    Change in total travel for the 75 shorter paths", 18, 650)
    label(532, 145, "Three-command travel minus previous four-command travel", color=muted)
    for t in (-100, 0, 100, 200, 300, 400):
        y = 327-.35*t
        label(587, y+5, f"{t}°", 13, 500, muted, "end")
        bar(600, y, 502, 1, muted if t == 0 else gray)
    for i, record in enumerate(costs):
        d = record["upper_deg"]-record["previous_deg"]
        x = 602+i*6.65
        bar(x, 327-max(0, d*.35), 5.3, max(.5, abs(d)*.35), amber if d > 0 else teal)
    label(614, 211, "71 require more rotation", 16, 650, amber)
    label(646, 384, "4 also reduce travel", 15, 650, teal)
    bar(32, 420, 1076, 1, gray)
    label(32, 450, "Each bar in B is one task, ordered by travel change. The comparison uses "
          "verified paths, without a speed or switching-time model.", 15, 400, muted)
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    args.output.write_text(figure(), encoding="utf8", newline="\n")
