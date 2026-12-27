"""Build publication figures only from the archived summary."""
import argparse
import json
from pathlib import Path
from xml.sax.saxutils import escape

INK = "#132e45"
MUTED = "#496277"
FAINT = "#dce7ee"
TEAL = "#007669"
BLUE = "#425bad"
RUST = "#ac511b"
ROBOTS = [("all", "All robots"), ("panda", "Panda"), ("iiwa", "iiwa"), ("ur5e", "UR5e")]


class Figure:
    def __init__(self, title, subtitle, height):
        self.svg = [f'<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1160 {height}" role="img">',
                    f'<title>{escape(title)}</title>', '<rect width="100%" height="100%" fill="white"/>',
                    '<g font-family="Segoe UI,Arial,sans-serif" font-variant-numeric="tabular-nums">']
        self.text(30, 40, title, 26, weight=650)
        self.text(30, 69, subtitle, 16, MUTED)
        self.rect(30, 89, 1100, 1, FAINT)

    def text(self, x, y, msg, size=15, color=INK, weight=400, anchor="start"):
        self.svg.append(f'<text x="{x:.2f}" y="{y:.2f}" fill="{color}" font-size="{size}" '
                        f'font-weight="{weight}" text-anchor="{anchor}">{escape(str(msg))}</text>')

    def rect(self, x, y, width, height, color):
        self.svg.append(f'<rect x="{x:.2f}" y="{y:.2f}" width="{width:.2f}" height="{height:.2f}" '
                        f'fill="{color}"/>')

    def finish(self):
        return "\n".join(self.svg+["</g></svg>", ""])


def figure(report):
    overall = report["all"]["offline"]
    n = overall["n"]
    f = Figure("How many single-joint commands are necessary?",
               f'{n} new Cartesian goals   /   1 mm tolerance   /   200 ms per online query   /   '
               'offline bounds computed separately', 582)
    f.text(30, 128, "A    Exact count established offline", 19, weight=650)
    f.text(604, 128, "B    Online reduction in commands", 19, weight=650)
    f.rect(574, 111, 1, 379, FAINT)
    for x, col, label in ((30, BLUE, "Geometry only"), (236, TEAL, "With continuous exclusions")):
        f.rect(x, 152, 14, 12, col)
        f.text(x+21, 163, label, 14, MUTED)
    f.text(604, 163, "Guarded multi-IK minus sparse IK, paired 95% intervals", 15, MUTED)
    effects = [report[key]["offline"]["sparse_vs_guard64"] for key, _ in ROBOTS]
    points = [-x for effect in effects if "commands" in effect for x in effect["commands"]["ci95"]]
    lo, hi = min([0]+points), max([1]+points)

    def px(x):
        return 733+224*(x-lo)/(hi-lo)

    f.rect(px(0), 190, 1, 245, MUTED)
    for i, ((key, label), effect) in enumerate(zip(ROBOTS, effects)):
        r = report[key]["offline"]
        y = 210+65*i
        w = 650 if i == 0 else 400
        f.text(30, y+5, label, weight=w)
        for j, (k, color) in enumerate((("geometric_tight", BLUE), ("tight", TEAL))):
            f.rect(131, y-13+j*19, 290, 13, "#eff4f7")
            f.rect(131, y-13+j*19, 290*r[k]/r["n"], 13, color)
            f.text(436, y-1+j*19, f'{r[k]} / {r["n"]}', 14, color, 600)
        f.text(604, y+5, f'{label} ({effect["common_all"]})', 15, weight=w)
        if "commands" in effect:
            d = effect["commands"]
            a, b = [-x for x in d["ci95"][::-1]]
            col = TEAL if i == 0 else BLUE
            f.rect(px(a), y-2, px(b)-px(a), 3, col)
            f.rect(px(-d["delta"])-5, y-6, 11, 11, col)
            f.text(1125, y+5, f'{-d["delta"]:.2f}  [{a:.2f}, {b:.2f}]', 14, col, 600, "end")
    f.text(px(0), 451, "0", 13, MUTED, anchor="middle")
    gain = overall["tight_gain_pp"]
    a, b = gain["ci95"]
    f.text(30, 482, f'Gain of {gain["delta"]:.2f} percentage points  [{a:.2f}, {b:.2f}]', 16, TEAL, 600)
    f.text(604, 482, "Positive values mean fewer commands with sparse IK.", 15, MUTED)
    f.rect(30, 506, 1100, 1, FAINT)
    f.text(30, 534, "A   Both lower bounds use the same pool of verified paths. Unresolved scenes stay in the denominator.", color=MUTED)
    f.text(30, 559, "B   Counts in parentheses are scenes solved by both methods in all three runs. Resampling is by scene within robot.", color=MUTED)
    return f.finish()


def comparisons(report):
    f = Figure("Online planning under the same 200 ms budget",
               "Each group has its own task definition. Success uses all scenes. Quality uses the four-way match within each group.", 598)
    for i, (group, title, names) in enumerate((
            ("position", "A    Cartesian goals", ("First IK", "Guarded multi-IK", "Sparse, direct subsets", "Sparse + detours")),
            ("blocked", "B    Fixed, order-blocked endpoints", ("Anytime", "Fixed pair", "Mann + refinement", "RRT + optimization")))):
        data = report["all"][group]
        y = 124+i*218
        f.text(30, y, title, 19, weight=650)
        f.text(1130, y, f'{data["n"]} scenes   /   {data["common"]} common to all methods', color=MUTED, anchor="end")
        for x, label in ((230, "Method"), (455, "Verified per run"), (624, "Success"),
                         (775, "Commands"), (957, "Travel (deg)"), (1128, "First path (ms)")):
            f.text(30 if x == 230 else x, y+29, label, 14, MUTED, 500, "start" if x == 230 else "end")
        for j, (name, m) in enumerate(zip(names, data["methods"].values(), strict=True)):
            h = y+60+j*34
            if j % 2 == 0:
                f.rect(27, h-22, 1106, 32, "#f1f6f9")
            f.text(30, h, name, 16, weight=500)
            verified = m["verified"]
            f.text(455, h, " / ".join(map(str, verified)), 16, anchor="end")
            f.text(624, h, f'{100*sum(verified)/(len(verified)*data["n"]):.2f}%', 16, TEAL, 600, "end")
            for x, key in ((775, "commands"), (957, "rotation_deg"), (1128, "first_ms")):
                msg = f'{m["common"][key]:.2f}' if "common" in m else "–"
                f.text(x, h, msg, 16, anchor="end")
    f.rect(30, 531, 1100, 1, FAINT)
    f.text(30, 561, "The four-way match requires a verified solution in all three runs. The primary comparison uses a separate two-method match.", 15, MUTED)
    return f.finish()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("directory", type=Path)
    root = parser.parse_args().directory
    report = json.loads((root/"summary.json").read_text(encoding="utf8"))
    for name, render in (("primary", figure), ("online", comparisons)):
        (root/(name+".svg")).write_text(render(report), encoding="utf8")
