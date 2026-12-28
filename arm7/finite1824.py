"""Finite command layers. The graph and the box driver are geometry-independent.

Axes, progress entries and parameter indices are zero-based. Returned commands
are one-based, as in the controller. Use one consistent angle unit throughout.
"""
from collections.abc import Callable, Iterator
from dataclasses import dataclass
from enum import Enum, auto
from itertools import combinations, product
from math import inf, isfinite, prod

Counts = tuple[int, ...]
Box = tuple[tuple[float, float], ...]
Point = tuple[float, ...]
Path = tuple[tuple[int, float], ...]


class Status(Enum):
    EXCLUDED = auto()  # impossible throughout this box
    VERIFIED = auto()  # true at the single probe selected for this box
    UNKNOWN = auto()


def _natural(x):
    return type(x) is int and x >= 0


def groups(n: int, k: int) -> Iterator[Counts]:
    """Stars and bars, omitting exactly the multisets with no reduced word."""
    if not _natural(n) or not n or not _natural(k):
        raise ValueError("Expected a positive axis count and a nonnegative layer")
    for cuts in combinations(range(n+k-1), n-1):
        bars = (-1, *cuts, n+k-1)
        counts = tuple(b-a-1 for a, b in zip(bars, bars[1:]))
        if 2*max(counts) <= k+1:
            yield counts


def size(counts: Counts) -> tuple[int, int]:
    """Numbers of grid vertices and directed geometric edges before pruning."""
    vertices = prod(m+1 for m in counts)
    return vertices, sum(vertices//(m+1)*m for m in counts)


def slots(counts: Counts) -> tuple[Counts, ...]:
    """Parameter index of every occurrence. Final angles first, then temporaries."""
    if not counts or not all(map(_natural, counts)):
        raise ValueError("Invalid counts")
    final = 0
    temporary = sum(m > 0 for m in counts)
    chains = []
    for m in counts:
        if m:
            chains.append((*range(temporary, temporary+m-1), final))
            temporary += m-1
            final += 1
        else:
            chains.append(())
    return tuple(chains)


def parameterize(n: int, commands: Path) -> tuple[Counts, Point]:
    """Invert the occurrence map for a reduced joint word."""
    if not _natural(n) or not n:
        raise ValueError("Invalid axis count")
    chains = [[] for _ in range(n)]
    previous = None
    for j, angle in commands:
        if not _natural(j) or not 1 <= j <= n or j == previous or not isfinite(angle):
            raise ValueError("Expected a reduced word with finite targets")
        chains[j-1].append(angle)
        previous = j
    finals = tuple(c[-1] for c in chains if c)
    return tuple(map(len, chains)), finals+tuple(x for c in chains for x in c[:-1])


@dataclass(frozen=True)
class Cell:
    """Local inputs to both predicates. The point is shared by every graph edge."""
    start: Point
    indices: tuple[Counts, ...]
    box: Box
    point: Point

    def pose(self, progress: Counts) -> Point:
        return tuple(self.point[chain[r-1]] if r else x
                     for x, chain, r in zip(self.start, self.indices, progress, strict=True))

    def intervals(self, progress: Counts) -> Box:
        return tuple(self.box[chain[r-1]] if r else (x, x)
                     for x, chain, r in zip(self.start, self.indices, progress, strict=True))

    def target_slot(self, progress: Counts, axis: int) -> int:
        return self.indices[axis][progress[axis]]


def _advance(state: Counts, axis: int, step: int) -> Counts:
    return state[:axis]+(state[axis]+step,)+state[axis+1:]


def route(counts: Counts, edge: Callable[[Counts, int], Status]) -> tuple[Status, Counts]:
    """Compute both reachability masks. Only VERIFIED returns a zero-based word.

    Each geometric edge is queried at most once. UNKNOWN is possible in the
    outer graph but can never enter the inner graph.
    """
    if not counts or not all(map(_natural, counts)):
        raise ValueError("Invalid counts")
    n = len(counts)
    active = [j for j, m in enumerate(counts) if m]
    root = (0,)*n
    reachable = {root: 1 << n}
    verified = reachable.copy()
    for r in product(*(range(m+1) for m in counts)):
        if r not in reachable:
            continue
        for j in active:
            bit = 1 << j
            if r[j] == counts[j] or not (reachable[r] & ~bit):
                continue
            verdict = edge(r, j)
            if verdict is Status.EXCLUDED:
                continue
            nxt = _advance(r, j, 1)
            reachable[nxt] = reachable.get(nxt, 0) | bit
            if verdict is Status.VERIFIED and verified.get(r, 0) & ~bit:
                verified[nxt] = verified.get(nxt, 0) | bit
    if counts not in reachable:
        return Status.EXCLUDED, ()
    if counts not in verified:
        return Status.UNKNOWN, ()
    rev = []
    state = counts
    banned = 0
    while state != root:
        choices = verified[state] & ~banned
        banned = choices & -choices
        j = banned.bit_length()-1
        rev.append(j)
        state = _advance(state, j, -1)
    return Status.VERIFIED, tuple(reversed(rev))


Endpoint = Callable[[Cell, Counts], Status]
Sweep = Callable[[Cell, Counts, int], Status]


def classify(cell: Cell, endpoint: Endpoint, sweep: Sweep) -> tuple[Status, Path]:
    """Check one cell. Predicates must honor the three-valued Status contract."""
    counts = tuple(map(len, cell.indices))
    if (not all(map(isfinite, cell.start)) or len(cell.start) != len(counts)
            or len(cell.box) != sum(counts)
            or cell.indices != slots(counts) or len(cell.point) != len(cell.box)
            or not all(isfinite(lo) and lo <= x <= hi and isfinite(hi)
                       for (lo, hi), x in zip(cell.box, cell.point))):
        raise ValueError("Invalid cell or probe outside the box")
    goal = endpoint(cell, counts)
    if goal is Status.EXCLUDED:
        return Status.EXCLUDED, ()

    def check(r, j):
        dest = cell.target_slot(r, j)
        src = cell.indices[j][r[j]-1] if r[j] else None
        a = cell.box[src] if src is not None else (cell.start[j],)*2
        b = cell.box[dest]
        if a[0] == a[1] == b[0] == b[1]:
            return Status.EXCLUDED
        verdict = sweep(cell, r, j)
        current = cell.point[src] if src is not None else cell.start[j]
        if verdict is Status.VERIFIED and current == cell.point[dest]:
            return Status.UNKNOWN
        return verdict

    status, word = route(counts, check)
    if status is not Status.VERIFIED:
        return status, ()
    if goal is not Status.VERIFIED:
        return Status.UNKNOWN, ()
    progress = [0]*len(counts)
    path = []
    for j in word:
        path.append((j+1, cell.point[cell.indices[j][progress[j]]]))
        progress[j] += 1
    return Status.VERIFIED, tuple(path)


@dataclass(frozen=True)
class Layer:
    status: Status
    visited: int
    path: Path = ()


def search_layer(start: Point, limits: Box, k: int, endpoint: Endpoint, sweep: Sweep,
                 *, max_boxes: int, min_width: float = 0.) -> Layer:
    """Reference traversal of the full k-layer, with a global cell budget.

    A witness in any root suffices. Every root must close to exclude the layer.
    This depth-first driver makes no fairness or convergence claim.
    """
    if (not _natural(max_boxes) or not isfinite(min_width) or min_width < 0
            or len(start) != len(limits) or not start
            or not all(isfinite(a) and a <= x <= b and isfinite(b)
                       for (a, b), x in zip(limits, start))):
        raise ValueError("Invalid start, limits or budget")
    visited = 0
    unresolved = False
    for counts in groups(len(start), k):
        chains = slots(counts)
        root = [None]*k
        for j, chain in enumerate(chains):
            for index in chain:
                root[index] = limits[j]
        stack = [tuple(root)]
        while stack:
            if visited >= max_boxes:
                return Layer(Status.UNKNOWN, visited)
            box = stack.pop()
            visited += 1
            mid = tuple(min(b, max(a, a*.5+b*.5)) for a, b in box)
            verdict, path = classify(Cell(start, chains, box, mid), endpoint, sweep)
            if verdict is Status.VERIFIED:
                return Layer(verdict, visited, path)
            if verdict is Status.EXCLUDED:
                continue
            widths = [b-a for a, b in box]
            if not widths or max(widths) <= min_width:
                unresolved = True
                continue
            j = widths.index(max(widths))
            a, b = box[j]
            if not a < mid[j] < b:
                unresolved = True
                continue
            for interval in ((mid[j], b), (a, mid[j])):
                stack.append(box[:j]+(interval,)+box[j+1:])
    return Layer(Status.UNKNOWN if unresolved else Status.EXCLUDED, visited)


def bounds(layers: dict[int, Status], *, at_goal: bool, geometric: int = 1,
           witness: int | None = None) -> tuple[int, int | float]:
    """Combine a verified start test, layer records and optional independent bounds."""
    if (not _natural(geometric) or type(at_goal) is not bool
            or any(not _natural(k) or not k or not isinstance(v, Status)
                   for k, v in layers.items())
            or (witness is not None and not _natural(witness))):
        raise ValueError("Invalid bounds input")
    if at_goal:
        return 0, 0
    lower = 1
    while layers.get(lower) is Status.EXCLUDED:
        lower += 1
    lower = max(lower, geometric)
    upper = min((k for k, v in layers.items() if v is Status.VERIFIED), default=inf)
    if witness is not None:
        upper = min(upper, witness)
    if lower > upper:
        raise ValueError("Inconsistent bounds")
    return lower, upper
