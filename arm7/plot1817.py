"""Paired travel and residual savings at matched command counts."""
import argparse
import json
import math
from pathlib import Path


def figure(report):
    data = report["200"]["equal_all"]
    navy, grey, teal, rust, blue = "#17354a", "#506578", "#00776d", "#b44e2b", "#4869ab"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 420" role="img">',
           '<title>Local angle refinement on matched development scenes</title>',
           '<rect width="1120" height="420" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, text, size=15, color=navy, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{text}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    label(32, 41, "How much does local angle refinement explain?", 25, weight=650)
    label(32, 69, f'{data["n"]} scenes with equal command counts across all three methods in each of three runs'
          '    /    200 ms per query', 16, grey)
    rect(32, 88, 1056, 1, "#dae1e7")
    rect(525, 112, 1, 238, "#dae1e7")
    label(32, 124, "A    Mean joint travel", 19, weight=650)
    labels = [("mann", "Mann adaptation", rust), ("refined", "Mann + refinement", blue),
              ("anytime", "Interleaved search", teal)]
    scale = 438/max(data["degrees"].values())
    for i, (key, name, color) in enumerate(labels):
        value = data["degrees"][key]
        y = 165+70*i
        label(32, y, name, 16)
        label(484, y, f"{value:.2f}°", 16, color, 650, "end")
        rect(32, y+10, 452, 17, "#edf1f4")
        rect(32, y+10, value*scale, 17, color)
    label(551, 124, "B    Remaining advantage of interleaved search", 19, weight=650)
    label(551, 154, f'{data["less"]} shorter     /     {data["tied"]} tied     /     {data["more"]} longer', 15, grey)
    bars = sorted(((s["degrees"][1]-s["degrees"][2], s["seed"]) for s in data["scenes"]), reverse=True)
    hi = max(50, 50*math.ceil(bars[0][0]/50))
    lo = min(-50, 50*math.floor(bars[-1][0]/50))
    scale = 158/(hi-lo)
    zero = 180+scale*hi
    for mark in (hi, 0, lo):
        y = zero-mark*scale
        rect(611, y, 476, 1, "#95a6b3" if not mark else "#d9e1e7")
        label(602, y+5, f"{mark}°", 13, grey, anchor="end")
    width = 476/len(bars)
    for i, (v, seed) in enumerate(bars):
        out.append(f"<g><title>Seed {seed}: {v:+.2f}°</title>")
        rect(611+i*width, min(zero, zero-v*scale), width*.85, abs(v)*scale, teal if v >= 0 else blue)
        out.append("</g>")
    rect(32, 362, 1056, 1, "#dae1e7")
    label(32, 390, f'Mean saving vs. refined Mann: {-data["delta"]:.2f}°'
          f'   (95% CI: {-data["ci95"][1]:.2f}° to {-data["ci95"][0]:.2f}°)', 15, navy, 600)
    label(551, 390, "One bar per scene, refined Mann minus interleaved search.", 15, grey)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=Path("examples/phase1817"))
    root = parser.parse_args().folder
    report = json.loads((root/"summary.json").read_text(encoding="utf8"))
    (root/"comparison.svg").write_text(figure(report), encoding="utf8", newline="\n")
