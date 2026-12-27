"""Signed paired differences for the independent Phase 18.5 experiment."""
import argparse
import json
from math import ceil
from pathlib import Path


def figure(result):
    rows = [(cohort, robot, data["pairs"][0]) for cohort, entries in result["test"].items()
            for robot, data in entries.items()]
    ink, light, teal, red = "#18344a", "#d3dee5", "#00776a", "#a94319"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1270 620" role="img">',
           '<title>Independent scenes. Paired differences between warm search and optimized RRT</title>',
           '<rect width="1270" height="620" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, text, size=15, bold=False, color=ink, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" text-anchor="{anchor}" font-size="{size}" '
                   f'font-weight="{650 if bold else 400}" fill="{color}">{text}</text>')

    def line(x, y, end, bottom, color=light, width=1):
        out.append(f'<path d="M{x} {y} L{end} {bottom}" fill="none" stroke="{color}" stroke-width="{width}"/>')

    label(32, 40, "Independent evaluation   /   200 ms per planner", 25, True)
    label(32, 70, "Warm interval search minus optimized RRT-Connect     ·     576 scenes     ·     3 timing repetitions", 17)
    line(32, 91, 1235, 91)
    for y in (176, 356):
        out.append(f'<rect x="28" y="{y}" width="1210" height="38" rx="3" fill="#edf4f7"/>')
    labels = {"all": "All robots", "panda": "Panda", "iiwa": "iiwa", "ur5e": "UR5e"}
    for i, (cohort, robot, pair) in enumerate(rows):
        y = 200+i*41+(16 if i >= 4 else 0)
        if robot == "all":
            label(37, y, cohort.capitalize(), 16, True)
        label(129, y, labels[robot], 15, robot == "all")
        label(241, y, pair["common_all"], 15, robot == "all", anchor="end")
    label(241, 155, "Paired n", 14, True, anchor="end")
    columns = [("success_pp", "Success (pp)", 2, True),
               ("commands", "Commands", .5, False),
               ("rotation_deg", "Joint travel (°)", 10, False)]
    for j, (key, title, step, high_good) in enumerate(columns):
        x = 272+324*j
        lower = min(r[key]["ci95"][0] for _, _, r in rows)
        upper = max(r[key]["ci95"][1] for _, _, r in rows)
        lo = -step*max(1, ceil(-lower/step))
        hi = step*max(1, ceil(upper/step))

        def pos(v):
            return x+218*(v-lo)/(hi-lo)

        label(x, 122, title, 17, True)
        for t in (lo, 0, hi):
            label(pos(t), 155, f"{t:g}", 14, anchor="middle")
            line(pos(t), 166, pos(t), 517, "#738897" if not t else light)
        for i, (_, robot, pair) in enumerate(rows):
            y = 195+i*41+(16 if i >= 4 else 0)
            a, b = pair[key]["ci95"]
            delta = pair[key]["delta"]
            color = ink if a <= 0 <= b else teal if (delta > 0) == high_good else red
            line(pos(a), y, pos(b), y, color, 3)
            out.append(f'<circle cx="{pos(delta)}" cy="{y}" r="5" fill="{color}">'
                       f'<title>{delta:.3f} [{a:.3f}, {b:.3f}]</title></circle>')
            label(x+290, y+5, f"{delta:+.2f}", 15, robot == "all", color, "end")
    line(32, 535, 1235, 535)
    label(32, 562, "Success uses all scenes. Paired n applies to commands and travel, where both planners succeeded in all three runs.", 15)
    label(32, 590, "Lines show 95% bootstrap intervals. Teal favors warm search, orange favors optimized RRT, and navy intervals include zero.", 15)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(figure(json.loads(args.input.read_text(encoding="utf8"))),
                           encoding="utf8", newline="\n")
