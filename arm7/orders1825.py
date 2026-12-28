"""Matched cell predicates and four order solvers for the finite horizon study."""
from functools import cache
from itertools import permutations

import numpy as np

from .boxes187 import obstructed
from .finite1824 import Cell, Status, route, slots
from .triples1812 import Orders, TOLERANCE

X, U, V = Status.EXCLUDED, Status.UNKNOWN, Status.VERIFIED
METHODS = ("words", "memo", "graph", "lazy")


def step(r, j):
    return r[:j]+(r[j]+1,)+r[j+1:]


@cache
def words(counts):
    """Reference only for k <= 4. Filter permutations before any geometry work."""
    if sum(counts) > 4:
        raise ValueError("Explicit baseline is limited to four commands")
    bag = tuple(j for j, m in enumerate(counts) for _ in range(m))
    return sorted({w for w in permutations(bag) if all(a != b for a, b in zip(w, w[1:]))})


def explicit(counts, edge, goal):
    best = X
    for word in words(counts):
        r = (0,)*len(counts)
        status = goal
        for j in word:
            result = edge(r, j)
            if result == X:
                break
            if result == U:
                status = U
            r = step(r, j)
        else:
            if status == V:
                return V, word
            if goal == U:
                return U, ()
            best = U
    return best, ()


def memo(counts, edge, goal):
    """Lexicographic DFS. Share geometric queries and memoize suffix decisions."""
    test = cache(edge)

    @cache
    def visit(r, last, need_witness):
        if r == counts:
            return (V if need_witness else U), ()
        best = X
        for j, m in enumerate(counts):
            if m == r[j] or last == j:
                continue
            child = step(r, j)
            # After j every further j needs a separator. Other axes may start.
            remaining = sum(counts)-sum(child)
            if any(2*(a-b) > remaining+(i != j)
                   for i, (a, b) in enumerate(zip(counts, child))):
                continue
            s = test(r, j)
            if s == X:
                continue
            verdict, suffix = visit(child, j, need_witness and s == V)
            if verdict == V:
                return V, (j,)+suffix
            if verdict == U:
                if not need_witness:
                    return U, ()
                best = U
        return best, ()

    try:
        return visit((0,)*len(counts), -1, goal == V)
    finally:
        visit.cache_clear()


def lazy(counts, edge, goal):
    """Propose a complete word on the optimistic graph, test outside in.

    First seek any possible word, then, if necessary, one verified word.
    During the second pass unknown edges can be skipped, never used for a cut.
    """
    test = cache(edge)
    blocked = set()
    for require in (False, True):
        while True:
            status, word = route(counts, lambda r, j: X if (r, j) in blocked else V)
            if status == X:
                return (U if require else X), ()
            r = (0,)*len(counts)
            path = []
            for j in word:
                path.append((r, j))
                r = step(r, j)
            pending = []
            for i in range(len(path)):
                key = path[i//2 if i % 2 == 0 else -1-i//2]
                result = test(*key)
                if result == X or (require and result == U):
                    blocked.add(key)
                    break
                if result == U:
                    pending.append(key)
            else:
                if goal == U:
                    return U, ()
                if not pending:
                    return V, word
                blocked.update(pending)
                break
    raise AssertionError("Unreachable search state")


def solve(method, counts, edge, goal):
    if method not in METHODS:
        raise ValueError("Unknown solver")
    if goal == X:
        return X, ()
    if method == "words":
        return explicit(counts, edge, goal)
    if method == "memo":
        return memo(counts, edge, goal)
    if method == "lazy":
        return lazy(counts, edge, goal)
    status, word = route(counts, edge)
    return (U, ()) if goal == U and status == V else (status, word)


def inspect(arc, method, counts, box, point):
    """One nondegenerate continuous box, using the frozen collision primitives."""
    indices = slots(counts)
    active = tuple(j for j, m in enumerate(counts) if m)
    order = Orders(arc, active)
    cell = Cell(order.start, indices, box, point)
    end = cell.pose(counts)
    if obstructed(arc, end, [(j, box[indices[j][-1]]) for j in active]):
        return X, ()
    goal = V if (not arc.d.ncon and
                 np.linalg.norm(arc.d.site("tcp").xpos-arc.arm.goal) <= TOLERANCE) else U

    def edge(r, j):
        # No hidden reuse across invocations. Only the search may share checks.
        order.cache.clear()
        order.verdicts.clear()
        pose = tuple(chain[t-1] if t else v for chain, t, v in zip(indices, r, cell.start))
        target = cell.target_slot(r, j)
        src = pose[j]
        a = box[src] if isinstance(src, int) else (src, src)
        if a[0] == a[1] == box[target][0] == box[target][1]:
            return X
        result = order.edge(pose, j, target, point, box)
        if result is None:
            return X
        if result or (point[src] if isinstance(src, int) else src) == point[target]:
            return U
        return V

    status, word = solve(method, counts, edge, goal)
    progress = [0]*len(counts)
    path = []
    for j in word:
        path.append((j+1, point[indices[j][progress[j]]]))
        progress[j] += 1
    return status, tuple(path)
