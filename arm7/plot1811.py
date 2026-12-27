"""Vector chart from the archived position cohort and a verified sparse detour."""
import argparse
import json
from pathlib import Path

from .phase1811 import DATA
from .replay1811 import select


def figure():
    summary = json.loads((DATA/"summary.json").read_text(encoding="utf8"))["fresh"]
    ink, muted, pale = "#163446", "#526978", "#dfebef"
    teal, orange, blue = "#007464", "#ac501c", "#51789b"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1140 466" role="img">',
           '<title>Sparse IK results on new development tasks and a Panda example</title>',
           '<rect width="1140" height="466" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def rect(x, y, w, h, fill):
        out.append(f'<rect x="{x}" y="{y}" width="{w}" height="{h}" rx="2" fill="{fill}"/>')

    def label(x, y, value, size=15, color=ink, weight=400, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" fill="{color}" '
                   f'font-weight="{weight}" text-anchor="{anchor}">{value}</text>')

    label(30, 39, "Sparse IK for sequential joint motion", 25, weight=650)
    label(30, 65, "192 new position tasks   /   Panda, iiwa and UR5e   /   200 ms planning budget", 16, muted)
    rect(30, 84, 1080, 1, pale)
    label(30, 118, "A    Commands per verified path", 19, weight=650)
    label(30, 145, "Mean number of scenes per run, three repetitions", color=muted)
    rect(30, 163, 18, 11, blue)
    label(56, 174, "First valid IK", 14)
    rect(209, 163, 18, 11, teal)
    label(235, 174, "Sparse IK + detours", 14)
    for y in (0, 50, 100):
        rect(70, 382-1.7*y, 461, 1, pale)
        label(59, 387-1.7*y, y, 13, muted, anchor="end")
    for i in range(2, 10):
        x = 99+57*(i-2)
        for m, color, dx in (("first64", blue, -10), ("sparse", teal, 10)):
            stats = summary["methods"][m]
            value = stats["command_hist"].get(str(i), 0)/len(stats["verified"])
            if not value:
                continue
            top = 382-1.7*value
            rect(x+dx-9, top, 18, 382-top, color)
            label(x+dx, top-5, f"{value:.0f}", 12, color, 650, "middle")
        label(x, 405, i, 14, anchor="middle")
    rect(555, 101, 1, 308, pale)
    label(580, 118, "B    Panda 34000016", 19, weight=650)
    label(580, 145, "Absolute targets in degrees, in execution order", color=muted)
    for method, title, y in (("first64", "First valid IK", 178), ("sparse", "Sparse IK + detours", 288)):
        _, _, e = select(34000016, method)
        a = e["audit"]
        label(580, y, title, 16, weight=650)
        label(1108, y, f'{a["commands"]} commands   /   {a["rotation_deg"]:.1f}° travel',
              15, muted, anchor="end")
        for i, (j, target) in enumerate(e["path"]):
            x = 580+i*66
            fill = blue if method == "first64" else orange if j == 2 else teal
            rect(x, y+12, 62, 51, fill)
            label(x+31, y+32, f"J{j}", 15, "white", 650, "middle")
            label(x+31, y+53, f"{target:.1f}°", 13, "white", anchor="middle")
    label(580, 382, "J2 first moves past its final angle to let J1 turn.", 15, orange, 650)
    label(580, 405, "J2 then returns to its target before J4 moves.", 15, muted)
    rect(30, 421, 1080, 1, pale)
    label(30, 449, "Panel A excludes failed queries. Labels are rounded to the nearest scene. "
          "Panel B shows the first repetition.", 15, muted)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", required=True, type=Path)
    args = parser.parse_args()
    args.output.write_text(figure(), encoding="utf8", newline="\n")
