"""Online planning and modeled execution, shown on separate scales."""
import argparse
import json
from pathlib import Path

from .phase1814 import DATA


def figure(folder):
    first, extra = [json.loads((f/"summary.json").read_text(encoding="utf8"))["all"]
                    for f in (folder, folder/"guard")]
    ink, muted, grid = "#153245", "#476173", "#d9e4eb"
    blue, teal, rust = "#396db1", "#007568", "#b54a19"
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 610" role="img">',
           '<title>Online planning time and combined time by stopping rule</title>',
           '<rect width="1100" height="610" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def text(x, y, s, size=15, weight=400, color=ink, anchor="start"):
        svg.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{s}</text>')

    def bar(x, y, w, h, color):
        svg.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" fill="{color}"/>')

    text(32, 40, "When should the planner stop?", 26, 650)
    text(32, 69, "Three runs per scene   /   200 ms soft cap   /   execution estimated at 90°/s, 360°/s² and 50 ms per command", color=muted)
    bar(32, 88, 1036, 1, grid)
    text(32, 119, "Policy", 16, 650)
    text(240, 119, "Planning (ms)", 16, 650, blue)
    text(540, 119, "Execution (s)", 16, 650, muted)
    text(764, 119, "Planning + execution (s)", 16, 650, teal)
    labels = dict(first="First path", fixed="Fixed 20 ms", adaptive="Adaptive", unranked="Without ranking",
                  full="Full search", sparse="Sparse IK", guard="Pending detours")
    for y, title, data, order in [
            (151, "A    Main comparison", first, ("first", "fixed", "adaptive", "unranked", "full", "sparse")),
            (388, "B    New development scenes", extra, ("adaptive", "guard", "full", "sparse"))]:
        text(32, y, title, 17, 650)
        text(1068, y, f'{data["common"]} of {data["scenes"]} scenes solved by all methods in all runs',
             14, 400, muted, "end")
        fastest = min(order, key=lambda k: data["methods"][k]["common"]["combined_s"])
        for i, name in enumerate(order):
            row = data["methods"][name]["common"]
            cy = y+31+i*31
            text(32, cy, labels[name], weight=650 if name == fastest else 400)
            bar(240, cy-11, row["ms"]*1.55, 10, blue)
            text(484, cy, f'{row["ms"]:.1f}', anchor="end")
            text(634, cy, f'{row["total_s"]:.3f}', color=muted, anchor="end")
            color = teal if name == fastest else ink
            bar(718, cy-11, row["combined_s"]*72, 10, teal if name == fastest else "#96b6b7")
            text(1068, cy, f'{row["combined_s"]:.3f}', weight=650, color=color, anchor="end")
    bar(32, 355, 1036, 1, grid)
    bar(32, 536, 1036, 1, grid)
    text(32, 565, "Bars start at zero. Green marks the lowest mean combined time in each cohort.", color=teal, weight=600)
    text(32, 589, "Timing excludes model setup and offline verification. Execution times are simulated, without hardware calibration.", color=muted)
    return "\n".join(svg+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=DATA)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(figure(args.input))
