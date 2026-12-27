"""Generate both charts from the saved portfolios, with time in simulation units."""
import argparse
from pathlib import Path

from .phase1813 import DATA
from .report1813 import archive, read


def figure(rows):
    ink, muted, grid = "#102d40", "#466376", "#dae6ec"
    teal, rust, blue = "#00755f", "#b24317", "#295eb2"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1150 490" role="img">',
           '<title>Effect of controller delay on sequential joint motion</title>',
           '<rect width="1150" height="490" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def text(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def line(x, y, u, v, color=grid, width=1):
        svg.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')

    text(32, 39, "How much does each extra command cost?", 26, weight=650)
    text(32, 67, "Rest-to-rest motion    /    90°/s speed limit    /    360°/s² acceleration limit    /    development scenes", color=muted)
    line(32, 87, 1118, 87)
    line(562, 105, 562, 420)
    text(32, 124, "A    When do three commands beat four?", 19, weight=650)
    text(32, 151, "Number of faster three-command paths among 75 fixed pairs", color=muted)
    cuts = []
    for r in rows:
        if r["bound"]:
            times = {p["source"]: p["motion_s"] for p in archive(r)}
            cuts.append(times["travel"]-times["previous"])
    for count in (0, 15, 30, 45, 60, 75):
        y = 364-2.4*count
        line(72, y, 522, y)
        text(62, y+5, count, 14, muted, anchor="end")
    for s in range(6):
        text(72+90*s, 387, s, 14, muted, anchor="middle")
    points = [(72, 364-2.4*sum(d < 0 for d in cuts))]
    for d in sorted(c for c in cuts if 0 < c < 5):
        x = 72+90*d
        points.extend([(x, points[-1][1]), (x, points[-1][1]-2.4)])
    points.append((522, points[-1][1]))
    coords = " ".join(f"{x:.2f},{y:.2f}" for x, y in points)
    svg.append(f'<polyline points="{coords}" stroke="{teal}" stroke-width="3" fill="none"/>')
    for s in (.05, 2.):
        count = sum(d < s for d in cuts)
        x, y = 72+90*s, 364-2.4*count
        svg.append(f'<circle cx="{x}" cy="{y}" r="4" fill="{ink}"/>')
        text(x+14, y+5, f"{count} at {s:g} s", 15, ink, 600)
    text(296, 416, "Delay per command (seconds)", 15, anchor="middle")

    row = next(r for r in rows if r["seed"] == 22200044)
    text(592, 124, "B    The fastest option changes twice", 19, weight=650)
    text(592, 151, "UR5e 22200044   /   time relative to four commands (ms)", color=muted)
    plans = row["frontier"]
    base = next(p["motion_s"] for p in plans if p["commands"] == 4)
    for ms in (-20, 0, 20, 40):
        y = 310-ms*2.4
        line(636, y, 1086, y)
        text(626, y+5, ms, 14, muted, anchor="end")
    for ms in range(0, 61, 10):
        text(636+7.5*ms, 387, ms, 14, muted, anchor="middle")
    for step in row["envelope"][1:]:
        ms = 1000*step["from_s"]
        x = 636+7.5*ms
        line(x, 194, x, 364, "#a8bcc8")
        text(x, 186, f"{ms:.1f} ms", 14, muted, 600, "middle")
    for p in plans:
        n = p["commands"]
        c = {3: teal, 4: blue, 5: rust}[n]
        y = 310-2400*(p["motion_s"]-base)
        end = y-144*(n-4)
        line(636, y, 1086, end, c, 2)
        text(1095, end+5, n, 16, c, 650)
    for i, step in enumerate(row["envelope"]):
        p = plans[step["index"]]
        n = p["commands"]
        a = 1000*step["from_s"]
        b = 1000*row["envelope"][i+1]["from_s"] if i+1 < len(row["envelope"]) else 60
        y = 310-2400*(p["motion_s"]-base)
        line(636+7.5*a, y-2.4*a*(n-4), 636+7.5*b, y-2.4*b*(n-4),
             {3: teal, 4: blue, 5: rust}[n], 5)
    text(861, 416, "Delay per command (milliseconds)", 15, anchor="middle")
    line(32, 439, 1118, 439)
    text(32, 469, "A uses the original four-command path and the refined three-command path. B highlights the fastest saved option.", color=muted)
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(figure(read(args.input)))
