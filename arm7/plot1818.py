"""Scene-level rotation reductions and independent online time curves."""
import argparse
import json
from pathlib import Path

from .phase1818 import MODES, TIMES
from .report1818 import DATA


def figure(report):
    rows = [s for s in report["per_scene"] if s["k"] == 2]
    rows.sort(key=lambda s: s["reference_deg"]-s["bounds"]["all"]["upper_deg"], reverse=True)
    navy, grey, faint = "#16334b", "#486176", "#e3eaf0"
    colors = ["#c76a27", "#05776c", "#475cad"]
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1120 470" role="img">',
           '<title>Nested path optimization and budget sensitivity for seven K=2 scenes</title>',
           '<rect width="1120" height="470" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def label(x, y, msg, size=15, color=navy, weight=400, align="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{align}">{msg}</text>')

    def box(x, y, w, h, color):
        out.append(f'<rect x="{x:.3f}" y="{y:.3f}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    label(30, 38, "Where does the extra rotation come from?", 25, weight=650)
    label(30, 66, f'{len(rows)} blocked development scenes requiring two extra commands at a fixed endpoint', 16, grey)
    box(30, 86, 1060, 1, faint)
    box(634, 106, 1, 308, faint)
    label(30, 122, "A    Travel saved by relaxing one constraint at a time", 18, weight=650)
    for x, text, col in zip((30, 202, 374), ("Temporary angles", "Joint order", "Joint allocation"), colors):
        box(x, 143, 14, 12, col)
        label(x+21, 154, text, 14)
    maximum = max(s["reference_deg"]-s["bounds"]["all"]["upper_deg"] for s in rows)
    for i, s in enumerate(rows):
        x, y = 126, 181+34*i
        label(30, y+14, s["seed"])
        total = 0.
        for mode, col in zip(MODES, colors):
            v = s["effects"][mode]["saved_deg"]
            width = 391*max(0., v)/maximum
            out.append(f'<g><title>{mode}: {v:.2f}°</title>')
            box(x, y, width, 17, col)
            out.append("</g>")
            x += width
            total += v
        label(x+9, y+14, f"{total:.2f}°", 14, weight=600)
    label(659, 122, "B    Remaining travel above offline paths", 18, weight=650)
    label(659, 154, "Mean across the same scenes, three runs each", 14, grey)
    gaps = [report["times"][str(t)]["k2_gap_to_offline_deg"] for t in TIMES]
    for i, (time, gap) in enumerate(zip(TIMES, gaps)):
        y = 179+39*i
        label(732, y+16, f"{time/1000:g} s", 15, align="end")
        width = 253*max(0., gap)/max(gaps)
        box(748, y, 253, 19, faint)
        box(748, y, width, 19, navy)
        label(1080, y+16, f"{gap:.2f}°", 15, weight=600, align="end")
    box(30, 422, 1060, 1, faint)
    label(30, 450, "A uses verified paths from nested offline searches. B uses checkpoints from new runs without prior paths.", 15, grey)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--folder", type=Path, default=DATA)
    folder = parser.parse_args().folder
    data = json.loads((folder/"summary.json").read_text(encoding="utf8"))
    (folder/"comparison.svg").write_text(figure(data), encoding="utf8", newline="\n")
