"""Vector figure for the Phase 18 paired native-geometry experiments."""
import argparse
import json
from pathlib import Path
from statistics import mean

COLORS = ("#8c470f", "#116c9a", "#00755b")
NAMES = ("continuous_any", "rrt", "warm")
LABELS = ("Continuous, cold", "RRT-Connect", "Continuous, warm")


def figure(report):
    data = report["results"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1100 545" role="img">',
           '<title>Phase 18. Budget sensitivity and paired travel savings on blocked scenes</title>',
           '<rect width="1100" height="545" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif" fill="#172f44">']

    def text(x, y, label, size=15, weight=400, anchor="start", color="#172f44"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{label}</text>')

    def line(x, y, u, v, color="#dbe4ec", width=1):
        out.append(f'<path d="M{x} {y} L{u} {v}" stroke="{color}" stroke-width="{width}"/>')

    text(37, 38, "Blocked scenes   /   72 fixed joint targets", 23, 650)
    text(37, 67, "Panda, iiwa and UR5e   ·   24 scenes per robot   ·   native collision geometry", 16)
    line(37, 87, 1060, 87)
    text(37, 122, "A    Verified plans by time budget", 18, 650)
    text(564, 122, "B    Travel saved versus RRT-Connect", 18, 650)
    text(564, 148, "Paired difference in degrees with 95% bootstrap interval", 14)
    for i, (k, name) in enumerate(zip(NAMES, LABELS)):
        x = (42, 224, 365)[i]
        line(x, 151, x+17, 151, COLORS[i], 4)
        text(x+23, 156, name, 14)
    ticks = (50, 200, 500)
    for n in range(0, 73, 12):
        y = 430-n*3.37
        line(73, y, 507, y)
        text(62, y+5, n, 14, anchor="end")
    for i, ms in enumerate(ticks):
        center = 145+i*145
        row = data[str(ms)]["blocked"]
        text(center, 455, f"{ms} ms", 15, 600, "middle")
        for j, k in enumerate(NAMES):
            vals = row["methods"][k]["verified"]
            value = mean(vals)
            x, height = center+(j-1)*39, value*3.37
            out.append(f'<rect x="{x-16}" y="{430-height}" width="32" height="{height}" '
                       f'fill="{COLORS[j]}"><title>{LABELS[j]} at {ms} ms: {vals}</title></rect>')
            text(x, 422-height, f"{value:.1f}".removesuffix(".0"), 14, 600, "middle")
    for deg in range(0, 201, 50):
        x = 674+deg*1.88
        line(x, 185, x, 430)
        text(x, 455, f"{deg}°", 14, anchor="middle")
    for i, ms in enumerate(ticks):
        pair = next(p for p in data[str(ms)]["blocked"]["pairs"] if p["ref"] == "rrt")
        y = 225+80*i
        text(564, y-3, f"{ms} ms", 16, 600)
        text(564, y+17, f'n = {pair["common_all"]}', 14)
        s = pair["rotation_deg"]
        low, high = [-x for x in reversed(s["ci95"])]
        x = 674-1.88*s["delta"]
        line(674+1.88*low, y, 674+1.88*high, y, COLORS[2], 3)
        out.append(f'<circle cx="{x}" cy="{y}" r="6" fill="{COLORS[2]}"/>')
        text(x, y-14, f'{-s["delta"]:.1f}°', 16, 600, "middle", COLORS[2])
    line(37, 477, 1060, 477)
    text(37, 502, "A   Mean count across three runs at 200 ms. Other budgets use one run each.", 14)
    text(37, 525, "B   Warm search and RRT must both succeed in every run at that budget. The paired cases vary by budget.", 14)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(figure(json.loads(args.input.read_text(encoding="utf8"))),
                           encoding="utf8", newline="\n")
