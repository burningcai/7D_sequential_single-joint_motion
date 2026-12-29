"""Display prespecified and secondary comparisons, keeping zero in every interval plot."""
import argparse
from html import escape
from math import ceil, floor
from pathlib import Path

from .report1830 import ROOT, compute


def render(report):
    blue, green, ink, muted = "#355f98", "#007365", "#132f46", "#4c6476"
    rows = []
    for ms in ("200", "1000", "5000"):
        cut = report["cuts"][ms]
        a, b = (cut["methods"][m]["own"] for m in ("full", "generic_bb"))
        rows.append((ms, a, b, cut["full_minus"]["generic_bb"]["own"]))
    aux = report["cuts"]["1000"]["full_minus"]
    lower = [(name, aux[m][k]) for m, k, name in (
        ("generic_bb", "fixed", "Per-word B&B · shared bound"),
        ("no_box_collision", "own", "No box collision · own path"),
        ("no_box_collision", "fixed", "No box collision · shared bound"),
        ("no_projection", "own", "No projection · own path"),
        ("no_projection", "fixed", "No projection · shared bound"))]
    effects = [r[-1] for r in rows+lower]
    lo = min(-5, 5*floor(min(r["ci"][0] for r in effects)/5))
    hi = max(5, 5*ceil(max(r["ci"][1] for r in effects)/5))
    x = lambda n: 525+325*(n-lo)/(hi-lo)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 652" width="1160" height="652">',
           '<title>Independent minimum-command decisions on 300 new scenes</title>',
           '<rect width="1160" height="652" fill="#fafcfc"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" font-size="16">']

    def label(px, y, msg, color=ink, size=16, bold=400, anchor="start"):
        svg.append(f'<text x="{px}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{bold}" text-anchor="{anchor}">{escape(msg)}</text>')

    def line(x1, y1, x2, y2, color, w=1):
        svg.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{w}"/>')

    def point(y, effect, color):
        a, b = effect["ci"]
        line(x(a), y, x(b), y, color, 3)
        for n in (a, b):
            line(x(n), y-6, x(n), y+6, color, 2)
        svg.append(f'<circle cx="{x(effect["pp"])}" cy="{y}" r="5.5" fill="{color}"/>')
        label(910, y+5, f'{effect["pp"]:+.2f}   [{a:+.2f}, {b:+.2f}]', color, 16, 600)

    label(34, 35, "PHASE 18.30     /     FROZEN BENCHMARK", green, 14, 700)
    label(34, 74, "How often does the planner establish the minimum command count?", ink, 27, 700)
    label(34, 104, "300 scenes, 3 robot models, 3 runs per method. Each method must find its own path and exclude all shorter ones.", muted)
    svg.append('<rect x="18" y="202" width="1124" height="49" rx="8" fill="#e3f2ee"/>')
    for a, b in ((152, 303), (387, 583)):
        line(x(0), a, x(0), b, "#738c9c", 1.5)
    for pos, name in [(34, "Budget"), (151, "Full"), (315, "Per-word B&B"), (525, "Full minus comparison (pp)"), (910, "Difference [95% CI]")]:
        label(pos, 141, name, muted, 15, 600)
    for i, (ms, a, b, effect) in enumerate(rows):
        y = 177+50*i
        label(34, y+5, ["200 ms", "1 s  *", "5 s"][i], ink, 17, 700)
        for total, px, c in ((a, 151, green), (b, 315, blue)):
            label(px, y+5, f"{total}/900  ({total/9:.1f}%)", c, 16, 600)
        point(y, effect, green)
    label(34, 333, "Secondary comparisons at 1 second", ink, 20, 700)
    label(34, 362, "Shared bound uses the shortest verified path available to any method in the same scene and run by 1 s.", muted, 15)
    for i, (name, effect) in enumerate(lower):
        y = 405+i*40
        label(34, y+5, name)
        point(y, effect, blue)
    for tick in (lo, 0, hi):
        label(x(tick), 603, str(tick), muted, 14, 400, "middle")
    line(34, 614, 1124, 614, "#d2dde3")
    label(34, 638, "* Primary comparison. Paired 95% percentile intervals resample scenes within robot models. Positive values favor Full.", muted, 15)
    return "\n".join(svg+["</g></svg>", ""])


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as stream:
        stream.write(render(compute(args.root)[0]))
