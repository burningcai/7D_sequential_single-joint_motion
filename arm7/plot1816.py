"""Show budget sensitivity and scene-level travel when the two command counts match."""
import argparse
from pathlib import Path
from zipfile import ZipFile

import numpy as np

from .report1816 import analyze, load, won


def figure(runs):
    stats = analyze(runs)
    pairs = []
    for block in zip(*runs[200], strict=True):
        paths = [(r["results"]["mann"], r["results"]["anytime"]) for r in block]
        if all(won(a) and won(b) and len(a["path"]) == len(b["path"]) for a, b in paths):
            delta = np.mean([a["audit"]["rotation_deg"]-b["audit"]["rotation_deg"] for a, b in paths])
            pairs.append((float(delta), block[0]["seed"]))
    same = stats["200"]["contrasts"]["mann"]["same_commands"]
    if len(pairs) != same["n"]:
        raise ValueError("Plot cohort differs from report")
    navy, grey, green, orange, blue = "#152f46", "#526577", "#00766a", "#bd522b", "#3c68ac"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 466" role="img">',
           '<title>Fixed endpoints: availability and joint travel</title>',
           '<rect width="1140" height="466" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, text, size=15, color=navy, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{text}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    label(32, 41, "Single-joint planning with fixed endpoints", 26, weight=650)
    label(32, 68, "Panda, iiwa and UR5e    /    Blocked development scenes    /    Native collision geometry", 16, grey)
    rect(32, 86, 1076, 1, "#d7e0e6")
    rect(519, 108, 1, 293, "#d7e0e6")
    label(32, 122, "A    Verified plans per run", 19, weight=650)
    label(32, 147, "Original 72 scenes at each deadline", 15, grey)
    methods = [("mann", "Mann adaptation", orange), ("rrt_opt", "RRT-Opt", blue), ("anytime", "Ours", green)]
    for x, (_, text, color) in zip((32, 210, 330), methods):
        rect(x, 165, 14, 12, color)
        label(x+20, 176, text, 14)
    for k, group in enumerate(("50", "200_original", "500")):
        y = 195+k*73
        label(32, y+31, group.split("_")[0]+" ms", 15, weight=600)
        for j, (key, _, color) in enumerate(methods):
            value = np.mean(stats[group]["methods"][key]["verified"])
            rect(112, y+19*j, 317, 13, "#edf1f4")
            rect(112, y+19*j, 317*value/72, 13, color)
            label(441, y+12+19*j, f"{value:.1f}", 14)
    label(551, 122, "B    Joint travel saved at equal command counts", 19, weight=650)
    label(551, 147, f'{len(pairs)} scenes matched in all three runs at 200 ms', 15, grey)
    label(551, 179, f'Mean saving  {-same["delta"]:.1f}°', 19, green, 650)
    label(1105, 179, f'{same["less"]} less   /   {same["more"]} more   /   {len(pairs)-same["less"]-same["more"]} tied',
          14, grey, anchor="end")
    high = max(50, 50*np.ceil(max(v for v, _ in pairs)/50))
    low = min(-50, 50*np.floor(min(v for v, _ in pairs)/50))
    scale = 185/(high-low)
    zero = 205+scale*high
    for mark in (high, 0, low):
        y = zero-mark*scale
        rect(614, y, 490, 1, "#94a7b5" if not mark else "#d7e0e6")
        label(605, y+5, f"{mark:.0f}°", 13, grey, anchor="end")
    width = 490/len(pairs)
    for i, (v, seed) in enumerate(sorted(pairs, reverse=True)):
        out.append(f"<g><title>Seed {seed} / {v:.2f}° saved</title>")
        rect(614+i*width, min(zero, zero-v*scale), width*.85, abs(v)*scale, green if v >= 0 else orange)
        out.append("</g>")
    rect(32, 416, 1076, 1, "#d7e0e6")
    label(32, 445, "200 ms averages three runs. Other budgets use one run.", 14, grey)
    label(551, 445, "One bar per scene, sorted by travel of Mann adaptation minus ours.", 14, grey)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("examples/phase1816/logs.zip"))
    p.add_argument("--output", type=Path, default=Path("examples/phase1816/comparison.svg"))
    args = p.parse_args()
    with ZipFile(args.input) as archive:
        data, _ = load(archive)
    args.output.write_text(figure(data), encoding="utf8", newline="\n")
