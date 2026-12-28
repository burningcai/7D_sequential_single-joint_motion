"""Render the paired time intervals and sweep counts directly from audited trials."""
import argparse
from pathlib import Path

from .report1825 import ROOT, read, describe, METHODS

INK, BLUE, GREEN, GREY = "#142d43", "#275f9e", "#087565", "#51687a"


def render(root=ROOT):
    rows = read(root)
    total = describe(rows)
    out = ['<svg xmlns="http://www.w3.org/2000/svg" width="1080" height="490" viewBox="0 0 1080 490">',
           '<title>Phase 18.25 · Paired planning time and swept-edge calls</title>',
           '<rect width="1080" height="490" fill="#f4f7fa"/>',
           '<g font-family="Segoe UI, Arial, sans-serif" fill="#142d43">']

    def text(x, y, label, size=15, color=INK, weight=400, align="start"):
        out.append(f'<text x="{x}" y="{y}" fill="{color}" font-size="{size}" '
                   f'font-weight="{weight}" text-anchor="{align}">{label}</text>')

    def line(x, y, end, bottom, color="#d6e0e7", width=1):
        out.append(f'<path d="M {x} {y} L {end} {bottom}" stroke="{color}" stroke-width="{width}"/>')

    text(31, 36, "PHASE 18.25     /     72 SCENES     /     3 ROBOTS", 14, GREEN, 700)
    text(31, 75, "Order search under the same box budget", 30, INK, 700)
    for x in (27, 552):
        out.append(f'<rect x="{x}" y="100" width="500" height="328" rx="10" fill="white"/>')
    text(46, 134, "Paired mean time difference (ms)", 20, INK, 600)
    text(46, 159, "95% interval     /     Negative favors the first method", 14, GREY)
    text(573, 134, "Sweep calls per pass", 20, INK, 600)
    text(573, 159, "Layers 1–3", 14, BLUE, 600)
    text(680, 159, "Layer 4", 14, GREEN, 600)
    for x in range(-80, 81, 40):
        pos = 273+2.55*x
        line(pos, 178, pos, 385, GREY if x == 0 else "#d6e0e7", 1.5 if x == 0 else 1)
        text(pos, 408, str(x), 13, GREY, align="middle")
    names = dict(words="Words", memo="Memo DFS", graph="Graph", lazy="Lazy")
    for i, (key, row) in enumerate(total["differences"].items()):
        a, b = key.split("_minus_")
        low, high = row["ci95_ms"]
        mu = row["mean_ms"]
        y = 216+73*i
        color = "#aa4d24" if low > 0 else GREEN if high < 0 else GREY
        text(47, y-17, f'{names[a]} − {names[b]}', 15, INK, 600)
        text(507, y-17, f'{mu:+.1f}   [{low:+.1f}, {high:+.1f}]', 14, color, 600, "end")
        line(273+2.55*low, y, 273+2.55*high, y, color, 4)
        out.append(f'<circle cx="{273+2.55*mu}" cy="{y}" r="6" fill="{color}"/>')
    for i, m in enumerate(METHODS):
        count = total["methods"][m]["sweeps"]
        early = sum(r["runs"][0][m]["stages"][:3][-1]["sweeps"] for r in rows)
        y = 212+58*i
        text(573, y-14, names[m], 15, INK, 600)
        text(1026, y-14, f'{early:,} + {count-early:,} = {count:,}', 14, GREY, 600, "end")
        line(573, y, 573+early/100, y, BLUE, 13)
        line(573+early/100, y, 573+count/100, y, GREEN, 13)
    text(31, 462, "Timing uses the median of three runs per scene. All methods reached identical bounds. Only 17 scenes entered layer 4.", 15, GREY)
    return "\n".join([*out, "</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", type=Path, default=ROOT)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        f.write(render(args.input))
