"""Plot observed K=2 savings alongside whole-cohort command changes."""
import argparse
import json
from pathlib import Path

from .schedule1819 import VARIANTS


def figure(report):
    def savings(row):
        return row["degrees"]["anytime"]-row["degrees"]["order"]

    rows = sorted(report["double"]["scenes"], key=savings, reverse=True)
    navy, grey, faint = "#16334b", "#486176", "#e3eaf0"
    green, orange = "#05776c", "#b94d22"
    height = max(640, 215+23*len(rows))
    out = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 {height}" role="img">',
           '<title>Rotation savings and changes in command count at 200 ms</title>',
           f'<rect width="1120" height="{height}" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, msg, size=15, color=navy, weight=400, align="start"):
        out.append(f'<text x="{x:.2f}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{msg}</text>')

    def box(x, y, w, h, color):
        out.append(f'<rect x="{x:.2f}" y="{y}" width="{w:.2f}" height="{h}" fill="{color}"/>')

    label(30, 38, "How much rotation can online search save in 200 ms?", 25, weight=650)
    label(30, 66, f'{report["n"]} blocked development scenes   /   {report["repeats"]} runs per scene'
          '   /   positive values indicate less travel than Anytime', 16, grey)
    box(30, 85, 1060, 1, faint)
    box(550, 106, 1, height-148, faint)
    label(30, 120, "A    Fixed pair, by scene", 19, weight=650)
    label(30, 145, f'{len(rows)} scenes with K = 2 across all four search schedules', 15, grey)
    lo = min([0]+[savings(r) for r in rows])
    hi = max([1]+[savings(r) for r in rows])
    scale = 295/(hi-lo)
    origin = 165-lo*scale
    box(origin, 158, 1, len(rows)*23, grey)
    for i, r in enumerate(rows):
        y = 174+23*i
        x = savings(r)
        label(30, y, r["seed"], 14, grey)
        box(origin+min(0, x)*scale, y-11, abs(x)*scale, 11, green if x >= 0 else orange)
        label(origin+x*scale+(7 if x >= 0 else -7), y, f'{x:.1f}°', 14, navy, 500,
              "start" if x >= 0 else "end")
    label(580, 120, "B    Mean savings in the same subset", 19, weight=650)
    label(580, 145, "Scene bootstrap, stratified by robot, 95% intervals", 15, grey)
    effects = report["double"]["effects"]["all"]
    lower = min([0]+[-v["ci95"][1] for v in effects.values() if v["n"]])
    upper = max([1]+[-v["ci95"][0] for v in effects.values() if v["n"]])

    def pos(x):
        return 590+480*(x-lower)/(upper-lower)

    box(pos(0), 183, 1, 170, grey)
    for i, (m, name) in enumerate(zip(VARIANTS, ("Fixed pair", "Multiple pairs", "Adaptive"))):
        y = 175+70*i
        v = effects[m]
        if not v["n"]:
            continue
        a, b = [-x for x in v["ci95"][::-1]]
        label(580, y, name, 16, weight=600)
        label(1080, y, f'{-v["delta"]:.2f}°   [{a:.2f}, {b:.2f}]', 16, align="end")
        box(pos(a), y+18, pos(b)-pos(a), 3, green)
        box(pos(-v["delta"])-6, y+13, 12, 12, green)
    box(580, 371, 510, 1, faint)
    label(580, 407, "C    Command count across the full cohort", 19, weight=650)
    label(580, 432, "Paired runs where both returned a verified path", 15, grey)
    for x, title in zip((800, 935, 1080), ("Fewer", "Equal", "More")):
        label(x, 470, title, 15, grey, 500, "end")
    for i, (m, name) in enumerate(zip(VARIANTS, ("Fixed pair", "Multiple pairs", "Adaptive"))):
        v = report["contrasts"]["anytime_to_"+m]
        ds = [r["delta"] for r in v["command_changes"]]
        y = 504+i*38
        label(580, y, name, 16, weight=600)
        label(800, y, sum(d < 0 for d in ds), 16, green, 600, "end")
        label(935, y, sum(r["both"] for r in v["counts"])-len(ds), 16, navy, 600, "end")
        label(1080, y, sum(d > 0 for d in ds), 16, orange, 600, "end")
    label(30, height-18, "K counts extra commands relative to the changed joints. Observed K may exceed the minimum.", 14, grey)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path)
    root = p.parse_args().directory
    svg = figure(json.loads((root/"summary.json").read_text(encoding="utf8")))
    (root/"comparison.svg").write_text(svg, encoding="utf8")
