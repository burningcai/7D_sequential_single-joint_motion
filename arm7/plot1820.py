"""Scene-level validation plot for Phase 18.20."""
import argparse
import json
from pathlib import Path


def figure(report):
    navy, grey, line = "#13344d", "#4d6579", "#dce5eb"
    teal, amber, blue = "#00766b", "#b34f22", "#465fa7"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 555" role="img">',
           '<title>Fixed-pair search on new blocked scenes at 200 ms</title>',
           '<rect width="1120" height="555" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def text(x, y, msg, size=15, color=navy, weight=400, anchor="start"):
        out.append(f'<text x="{x:.2f}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'fill="{color}" font-weight="{weight}">{msg}</text>')

    def rect(x, y, w, h, color):
        out.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{w:.2f}" height="{h:.2f}" fill="{color}"/>')

    primary = report["equal"]
    text(30, 38, "Does reordering reduce travel on new scenes?", 25, weight=650)
    text(30, 66, f'{report["n"]} blocked scenes   /   {report["repeats"]} runs per scene   /   '
         '200 ms per method   /   positive values favor fixed-pair search', 16, grey)
    rect(30, 84, 1060, 1, line)
    text(30, 120, "A    Mean rotation saved at equal command count", 18, weight=650)
    text(30, 146, "Paired scene bootstrap, 95% intervals", 15, grey)
    groups = [("All robots", primary)]+[(label, report["robots"][name]["equal"])
              for name, label in (("panda", "Panda"), ("iiwa", "iiwa"), ("ur5e", "UR5e"))]
    low = min([0]+[d["ci95"][0] for _, d in groups if d["n"]])
    high = max([.01]+[d["ci95"][1] for _, d in groups if d["n"]])

    def pos(x):
        return 190+245*(x-low)/(high-low)

    rect(pos(0), 180, 1, 188, grey)
    for i, (name, data) in enumerate(groups):
        y = 202+49*i
        text(30, y, f'{name} ({data["n"]})', weight=600 if i == 0 else 400)
        if not data["n"]:
            continue
        a, b = data["ci95"]
        color = teal if i == 0 else blue
        rect(pos(a), y-7, pos(b)-pos(a), 3, color)
        rect(pos(data["mean"])-5, y-11, 11, 11, color)
        text(605, y, f'{data["mean"]:.2f}°  [{a:.2f}, {b:.2f}]', 14, navy, 500, "end")
    text(pos(0), 388, "0°", 14, grey, anchor="middle")
    rect(630, 105, 1, 384, line)
    text(660, 120, "B    Where does the mean come from?", 18, weight=650)
    text(660, 146, "Each bar is a scene with a nonzero difference.", 15, grey)
    vals = [r["saved_deg"] for r in report["scenes"] if abs(r["saved_deg"]) > 1e-6]
    hi, lo = max([0]+vals), min([0]+vals)
    scale = 182/max(1, hi-lo)
    zero = 174+hi*scale
    dx = 422/max(1, len(vals))
    rect(660, zero, 422, 1, grey)
    for i, v in enumerate(vals):
        rect(660+i*dx, zero-max(0, v)*scale, .76*dx, abs(v)*scale, teal if v > 0 else amber)
    if hi:
        text(660, 167, f'{hi:+.1f}°', 14, grey)
    if lo:
        text(1083, 376, f'{lo:+.1f}°', 14, grey, anchor="end")
    for x, key, label, color in ((660, "improved", "improved", teal), (807, "tied", "tied", grey),
                                  (945, "worse", "worse", amber)):
        text(x, 419, f'{primary.get(key, 0)} {label}', 16, color, 650)
    if primary.get("trimmed") is not None:
        text(660, 461, f'Without the two largest gains, savings average {primary["trimmed"]:.2f}°.', 15)
    d = report["double"]
    if d["n"]:
        text(30, 432, f'Both strategies used two extra commands in {d["n"]} scenes across all runs.', 15)
        text(30, 461, f'That subset saved {d["mean"]:.2f}° on average, with a median of {d["median"]:.2f}°.', 15)
    rect(30, 497, 1060, 1, line)
    text(30, 528, "Savings = original travel minus fixed-pair travel. Only scenes with paired success and equal counts in every run are included.", 15, grey)
    return "\n".join(out+["</g></svg>", ""])


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    svg = figure(json.loads((root/"summary.json").read_text(encoding="utf8")))
    (root/"comparison.svg").write_text(svg, encoding="utf8")
