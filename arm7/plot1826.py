"""SVG summary from the verified archive. Labels refer to the two separate cohorts."""
import argparse
from math import log10
from pathlib import Path

from .report1826 import ROOT, summary


def render(root=ROOT):
    report = summary(root)
    rows = report["five"]
    if len(rows) != 3:
        raise ValueError("This figure is laid out for the three published examples")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1090" height="560" viewBox="0 0 1090 560">',
           '<title>Fourth-layer timing and verified five-command witnesses</title>',
           '<rect width="1090" height="560" fill="#f2f6f9"/>',
           '<g font-family="Segoe UI, Arial, sans-serif">']
    ink, grey, blue, green = "#152f45", "#475f73", "#255d9f", "#007565"

    def label(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    def line(x1, y1, x2, y2, color, width=1):
        out.append(f'<path d="M{x1} {y1} L{x2} {y2}" stroke="{color}" stroke-width="{width}"/>')

    label(28, 35, "PHASE 18.26    /    RETROSPECTIVE SEARCH", 14, green, 700)
    label(28, 78, "Ruling out all paths of four commands or less", 32, ink, 700)
    for x, w in ((24, 457), (499, 567)):
        out.append(f'<rect x="{x}" y="105" width="{w}" height="400" rx="10" fill="white"/>')
    label(44, 143, "Cost by search depth", 21, ink, 600)
    label(44, 169, "Median cumulative time in ms · log scale", 15, grey)
    for y, key, title, color in [(201, "cohort72", "18.25 · 17 reaching layer 4", blue),
                                  (225, "gap17", "18.22 · 17 prior [4, 5] cases", green)]:
        line(46, y-5, 75, y-5, color, 4)
        label(84, y, title, 15, color)
        coords = []
        for r in report["cohorts"][key]["depths"]:
            coords.append((107+95*(r["k"]-1), 403-50*log10(r["median_ms"])))
        if key == "cohort72":
            for i in range(-1, 4):
                h = 403-50*i
                line(99, h, 437, h, "#dce4eb")
                label(90, h+5, 10**i, 13, grey, 400, "end")
            for i in range(4):
                label(107+95*i, 484, f"k = {i+1}", 14, grey, 400, "middle")
        for (a, b), (c, d) in zip(coords, coords[1:]):
            line(a, b, c, d, color, 2)
        for a, b in coords:
            out.append(f'<circle cx="{a}" cy="{b}" r="4.5" fill="{color}"/>')
        label(402, coords[-1][1]+5, round(report["cohorts"][key]["depths"][-1]["median_ms"]), 14, color, 600)
    label(521, 143, "Three cases with a minimum of five", 21, ink, 600)
    label(521, 169, "All shorter layers closed · verified archived paths", 15, grey)
    for i, r in enumerate(rows):
        y = 210+i*98
        robot = "Panda" if r["robot"] == "panda" else "UR5e"
        label(521, y, f'{robot}   {r["seed"]}', 17, ink, 600)
        label(1045, y, f'{r["error_mm"]:.4f} mm error', 15, grey, 400, "end")
        axes = [j for j, _ in r["path"]]
        for h, (j, angle) in enumerate(r["path"]):
            x = 521+106*h
            fill = "#daf2ea" if axes.count(j) > 1 else "#ebf1f8"
            out.append(f'<rect x="{x}" y="{y+10}" width="98" height="53" rx="5" fill="{fill}"/>')
            label(x+49, y+31, f"J{j}", 15, green if axes.count(j) > 1 else ink, 700, "middle")
            label(x+49, y+53, f"{angle:.2f}°", 15, ink, 400, "middle")
    label(28, 539, "Green cells mark repeated joints. Angles are absolute and rounded for display. The goal tolerance is 1 mm.", 15, grey)
    return "\n".join([*out, "</g></svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--input", type=Path, default=ROOT)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(render(args.input))
