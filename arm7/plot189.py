"""Vector budget and latency figure from both development summaries."""
import argparse
import json
from pathlib import Path


def figure(summary, fresh):
    ink, muted, teal, blue, pale = "#173446", "#4c6472", "#047567", "#9abfdf", "#e6ebef"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 470" role="img">',
           '<title>Anytime planning on two development cohorts</title>',
           '<rect width="1160" height="470" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, t, size=15, weight=400, color=ink, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'text-anchor="{anchor}" fill="{color}">{t}</text>')

    def bar(x, y, w, h, color):
        out.append(f'<rect x="{x}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    label(30, 40, "Anytime planning   /   Native robot geometry", 25, 650)
    label(30, 67, "Panda, iiwa and UR5e    ·    Fixed IK endpoint per scene    ·    Development data", 16, color=muted)
    bar(30, 86, 1100, 1, pale)
    label(30, 120, "A    Plan availability by checkpoint", 18, 650)
    label(30, 144, "264 scenes, one continuous search per scene", color=muted)
    for x, name, color in ((30, "Gap ≤ 0.5°", teal), (171, "Other verified", blue), (340, "No plan", pale)):
        bar(x, 164, 16, 12, color)
        label(x+23, 176, name, 14)
    n = summary["groups"]["all"]["n"]
    for i, (time, stats) in enumerate(summary["curve"]["times"].items()):
        y = 196+i*35
        good, bounded = stats["verified"], stats["bounded"]
        label(98, y+16, f"{time} ms", 15, 650 if time == "200" else 400, anchor="end")
        for value, color in ((n, pale), (good, blue), (bounded, teal)):
            bar(112, y, 385*value/n, 22, color)
        label(120, y+16, bounded, 15, 650, "white")
        label(508, y+16, f"{good} verified", 14, 650 if time == "200" else 400)
    bar(630, 106, 1, 302, pale)
    label(658, 120, "B    First-plan latency at 200 ms", 18, 650)
    label(658, 144, f'{fresh["n"]} new blocked scenes, three timing repetitions', color=muted)
    label(658, 176, "95th percentile among successful runs", 14, 650)
    for i, (key, name) in enumerate((("multi", "Phase 18.6"), ("rrt_opt", "Optimized RRT"),
                                     ("anytime", "Anytime"))):
        y = 196+68*i
        r = fresh["methods"][key]
        value = r["p95_first_ms"]
        label(658, y+14, name, 15, 650)
        label(1128, y+14, f'{sum(r["verified"])/3:.0f} / {fresh["n"]} verified per run',
              14, color=muted, anchor="end")
        bar(658, y+24, 380, 15, pale)
        bar(658, y+24, value*380/200, 15, teal if key == "anytime" else blue)
        label(1128, y+38, f"{value:.1f} ms", 15, 650, anchor="end")
    bar(30, 418, 1100, 1, pale)
    label(30, 447, "The gap refers to total joint travel at the minimum command count. "
          "Collision replay is outside the planning timer.", 15, color=muted)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=Path("examples/phase189"))
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    main, fresh = [json.loads((folder/"summary.json").read_text(encoding="utf8"))
                   for folder in (args.input, args.input/"fresh")]
    args.output.write_text(figure(main, fresh), encoding="utf8", newline="\n")
