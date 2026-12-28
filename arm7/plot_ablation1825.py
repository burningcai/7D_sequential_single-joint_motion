"""Draw the ablation comparison directly from audited per-scene records."""
import argparse
from pathlib import Path

from .results1825 import OUT, summary


def render(root=OUT):
    data = summary(root)["overall"]
    names = dict(full="Full / memo DFS", generic_bb="Per-word B&B", no_chord="Without chord bound",
                 no_projection="Without projection", no_box_collision="Without box collision cuts",
                 no_repeat="Without repeated axes")
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="545" viewBox="0 0 1080 545">',
           '<title>Phase 18.25 · Paired ablations on 72 tasks</title>',
           '<rect width="1080" height="545" fill="#f5f8fa"/>',
           '<g font-family="Segoe UI, Arial, sans-serif">']
    ink, grey, blue, green = "#142d43", "#465d70", "#275f9e", "#087565"

    def text(x, y, label, size=15, color=ink, weight=400, anchor="start"):
        label = str(label).replace("&", "&amp;")
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{label}</text>')

    text(32, 34, "PHASE 18.25    /    PAIRED ABLATIONS    /    72 TASKS", 14, green, 700)
    text(32, 73, "Proving a supplied path optimal vs. solving from scratch", 30, ink, 700)
    text(32, 103, "Number of tasks with a matched lower and upper bound on the minimum command count", 17, grey)
    for x, title, color in [(288, "Same supplied paths", blue), (665, "From scratch", green)]:
        text(x, 145, title, 18, color, 600)
        for v in (0, 24, 48, 72):
            text(x+v*4, 170, v, 13, grey, anchor="middle")
    for i, (method, label) in enumerate(names.items()):
        y = 202+i*46
        text(32, y+5, label, 17, ink, 600 if i < 2 else 400)
        for x, field, color in [(288, "fixed", blue), (665, "own", green)]:
            count = data["methods"][method][field]
            for value, fill in [(72, "#dce6ec"), (count, color)]:
                out.append(f'<rect x="{x}" y="{y-9}" width="{value*4}" height="18" rx="3" fill="{fill}"/>')
            text(x+300, y+6, count, 17, color, 700)
    text(32, 490, "Left: all methods use the same 71 verified upper bounds for scoring. One task lacks a supplied path.", 15, grey)
    text(32, 516, "Right: each method must also find and verify its own path. Both panels retain all 72 tasks.", 15, grey)
    return "\n".join([*out, "</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=OUT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(render(args.input))
