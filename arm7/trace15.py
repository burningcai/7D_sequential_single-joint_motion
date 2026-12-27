"""Plot lower and upper bounds for a representative fixed-endpoint search."""
import argparse
from pathlib import Path

import numpy as np

from .audit12 import records
from .env import ReachEnv
from .ik import IKSolver
from .intervals import ArcChecker
from .phase14 import SOURCES
from .phase15 import RESOLUTION
from .propagate15 import Propagation


def example():
    seed = 11000074
    case = next(r for r in records(SOURCES["hard"]) if r["seed"] == seed)
    env = ReachEnv(hybrid=True, multi=True)
    env.reset(options=case["scene"])
    goal = next(IKSolver(env.arm).candidates(np.random.default_rng(seed)))[1]
    trace = []
    solver = Propagation(ArcChecker(env.scene, resolution=RESOLUTION), goal, epsilon=.1, trace=trace)
    solver.run()
    return solver.base, np.asarray(trace)


def plot(base, trace):
    count = int(trace[-1, 0])
    upper = trace[:, 2]
    lower = trace[:, 1]
    assert np.all(np.diff(lower) >= -1e-9) and np.all(np.diff(upper) <= 1e-9)
    assert np.all(lower <= upper+1e-9)
    svg = ['<svg xmlns="http://www.w3.org/2000/svg" viewBox="0 0 940 390">',
           '<rect width="940" height="390" rx="14" fill="#f7f9fc"/>',
           '<g font-family="Segoe UI, sans-serif" font-size="15" fill="#213651">',
           '<text x="35" y="41" font-weight="600" font-size="22">Total joint travel · 11000074</text>']
    x = lambda n: 77+605*n/count
    y = lambda deg: 308-16*(deg-122)
    for deg in (122, 125, 128, 131, 134):
        svg.append(f'<text x="63" y="{y(deg)+5}" text-anchor="end">{deg}°</text>')
        svg.append(f'<path d="M77 {y(deg)} H682" stroke="#cfdae6"/>')
    for n in [0, 50, 100, 150, 200, count]:
        svg.append(f'<text x="{x(n)}" y="333" text-anchor="middle">{n}</text>')
    svg.append('<text x="380" y="367" text-anchor="middle">Optimistic paths checked</text>')
    for index, (values, color, label) in enumerate([(upper, "#007973", "Feasible upper bound"),
                                                     (lower, "#ae5226", "Travel lower bound")]):
        line = f"M77 {y(base+values[0]):.2f}"
        for n in np.flatnonzero(np.diff(values))+1:
            line += f" H{x(n):.2f} V{y(base+values[n]):.2f}"
        line += " H682"
        svg.append(f'<path d="{line}" fill="none" stroke="{color}" stroke-width="3"/>')
        svg.append(f'<text x="733" y="{98+83*index}" fill="{color}">{label}</text>')
        svg.append(f'<text x="733" y="{128+83*index}" font-size="24">{base+values[-1]:.3f}°</text>')
    svg.extend(['<text x="733" y="264">Remaining gap</text>',
                f'<text x="733" y="294" font-size="24" font-weight="600">{upper[-1]-lower[-1]:.3f}°</text>',
                '</g></svg>'])
    return "\n".join(svg)+"\n"


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    args.output.write_text(plot(*example()), encoding="utf8")


if __name__ == "__main__":
    main()
