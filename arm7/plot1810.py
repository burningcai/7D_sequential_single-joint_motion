"""Draw the two sequential paths for one archived Panda query on the same angle scale."""
import argparse
from pathlib import Path

from .replay1810 import select


def figure():
    ink, subtle, line = "#143446", "#486677", "#d8e1e6"
    out = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 1080 485" role="img">',
           '<title>Two different joint targets for Panda scene 33000016</title>',
           '<rect width="1080" height="485" fill="white"/>',
           '<g font-family="Segoe UI,Arial,sans-serif">']

    def text(x, y, value, size=15, weight=400, color=ink, anchor="start"):
        out.append(f'<text x="{x}" y="{y}" font-size="{size}" font-weight="{weight}" '
                   f'fill="{color}" text-anchor="{anchor}">{value}</text>')

    text(30, 37, "One Cartesian goal, two IK solutions", 25, 650)
    text(30, 62, "Panda  /  33000016  /  First repetition  /  Bars show absolute joint travel per command",
         16, color=subtle)
    for x, at, title, color in ((30, "first", "First path", "#547aa3"), (560, "best", "Best path", "#007965")):
        item, _, event = select(33000016, "guard64", at=at)
        a = event["audit"]
        text(x, 104, f'{title}   ·   IK attempt {event["attempt"]}   ·   {event["ms"]:.2f} ms', 18, 650, color)
        text(x, 130, f'{a["commands"]} commands     {a["rotation_deg"]:.2f}° total     '
             f'{a["error_mm"]:.3f} mm error', 16, 600)
        q = item["scene"]["angles"].copy()
        for i, (j, target) in enumerate(event["path"]):
            y = 160+i*30
            delta = target-q[j-1]
            q[j-1] = target
            text(x, y+5, str(i+1), color=subtle)
            text(x+33, y+5, f"J{j}", weight=650)
            out.append(f'<rect x="{x+65}" y="{y-8}" width="{abs(delta)*3:.2f}" height="16" '
                       f'fill="{color}" rx="3"/>')
            text(x+468, y+5, f"{delta:+.2f}°", anchor="end")
    out.append(f'<path d="M30 426 H1050" stroke="{line}"/>')
    text(30, 459, "Signed labels indicate direction. The first plan moves J1 three times. "
         "The new endpoint lets each joint move once.", 16, color=subtle)
    return "\n".join(out+["</g></svg>"])+"\n"


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(figure(), encoding="utf8", newline="\n")
