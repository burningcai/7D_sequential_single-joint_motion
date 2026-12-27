"""Render the historical missed-contact example directly from an interval inspection."""
from math import ceil
from xml.sax.saxutils import escape


def diagram(case):
    start, target = case["start"], case["target"]
    count = ceil(abs(target-start)/.9)
    samples = [start+(target-start)*i/count for i in range(count+1)] if count else [start]
    left, right = sorted((start, target))
    if right-left < .1:
        left, right = left-.05, right+.05
    colors = dict(free="#167d75", blocked="#c53936", unknown="#f3b741")
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 960 350">',
           '<rect width="960" height="350" rx="14" fill="#f6f8fb"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="15" fill="#172d41">']

    def text(x, y, label, anchor="start", weight=400, size=15):
        svg.append(f'<text x="{x:.2f}" y="{y}" font-weight="{weight}" font-size="{size}" '
                   f'text-anchor="{anchor}">{escape(label)}</text>')

    def rect(x, y, w, h, color):
        svg.append(f'<rect x="{x:.3f}" y="{y}" width="{w:.3f}" height="{h}" fill="{color}"/>')

    def strip(lo, hi, top):
        def x(angle):
            return 64+(angle-lo)*832/(hi-lo)
        for cell in case["intervals"]:
            a, b = max(lo, cell["lo"]), min(hi, cell["hi"])
            if a < b:
                rect(x(a), top, x(b)-x(a), 26, colors[cell["status"]])
        for t in samples:
            if lo <= t <= hi:
                svg.append(f'<circle cx="{x(t):.2f}" cy="{top+13}" r="4" '
                           'stroke="white" stroke-width="1.4" fill="#152b40"/>')
        for i in range(5):
            t = lo+i*(hi-lo)/4
            text(x(t), top+48, f"{t:.3f}°", "middle", size=14)

    text(42, 39, f'J{case["joint"]}   /   {start:.3f}°  →  {target:.3f}°', weight=650, size=23)
    text(916, 38, f'Scene {case["seed"]}    ·    Command {case["command"]}', "end")
    text(44, 78, "Command range", weight=650)
    strip(left, right, 92)
    focus = case["edge"]["angle"]
    if focus is None:
        focus = (left+right)/2
    a, b = max(left, focus-.65), min(right, focus+.65)
    text(44, 192, "Detail around the checked angle", weight=650)
    strip(a, b, 206)
    for x, status in zip([54, 232, 411], colors):
        rect(x, 299, 16, 16, colors[status])
        text(x+25, 312, status.capitalize())
    svg.append('<circle cx="607" cy="307" r="5" fill="#152b40"/>')
    text(623, 312, "Original samples (step ≤ 0.9°)")
    return "\n".join([*svg, "</g></svg>"])+"\n"
