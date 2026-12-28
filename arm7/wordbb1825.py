"""Independent branch and bound on boxes of chronological command targets.

One root per reduced word. No support cover, progress DAG, order solver,
cross-word cache, or reuse from preceding layers. Batch processing only groups
equal-size FK calls. Shared bound and swept-contact primitives keep precision fixed.
"""
from itertools import product

import numpy as np

from .boxes187 import obstructed
from .cover1825 import RADII, WIDTH, probes_in
from .triples1812 import Orders, PAD, TOLERANCE


def strings(n, k):
    groups = {}
    for w in product(range(n), repeat=k):
        if any(a == b for a, b in zip(w, w[1:])):
            continue
        ids = sorted(set(w))
        final = [k-1-w[::-1].index(j) for j in ids]
        shape = "+".join(map(str, sorted((w.count(j) for j in ids), reverse=True)))
        groups.setdefault(shape, []).append((w, ids, final))
    return groups


def test_word(arc, word, ids, last, box, point):
    """Return -1 for a whole-box cut, +1 for a witness and 0 otherwise."""
    checker = Orders(arc, ids)
    end = list(checker.start)
    for j, t in zip(ids, last, strict=True):
        end[j] = point[t]
    if obstructed(arc, end, [(j, box[t]) for j, t in zip(ids, last, strict=True)]):
        return -1
    valid = not arc.d.ncon and np.linalg.norm(arc.d.site("tcp").xpos-arc.arm.goal) <= TOLERANCE
    pose = list(checker.start)
    for t, j in enumerate(word):
        prev = pose[j]
        src = box[prev] if isinstance(prev, int) else (prev, prev)
        if src[0] == src[1] == box[t][0] == box[t][1]:
            return -1
        decision = checker.edge(tuple(pose), j, t, point, box)
        if decision is None:
            return -1
        if decision or (point[prev] if isinstance(prev, int) else prev) == point[t]:
            valid = False
        pose[j] = t
    return int(valid)


def branch(arc, geo, entries, budget, cap):
    """Batched breadth-first queue. Split final targets first, then all targets."""
    words, axes, last = (np.array(x, dtype=int) for x in zip(*entries))
    d = axes.shape[1]
    queue = np.arange(len(entries))
    boxes = geo.limits[words]
    counts = dict(roots=len(entries), visited=0, rejected=0, cells=0, collision=0,
                  split=0, open=0)
    path = ()
    while len(queue):
        take = min(budget-counts["visited"], len(queue))
        if take == 0:
            counts["open"] += len(queue)
            break
        counts["open"] += len(queue)-take
        batch = queue[:take]
        boxes = boxes[:take]
        bounds = boxes[np.arange(take)[:, None], last[batch]]
        lower, spans = geo.bounds(axes[batch], bounds)
        if not np.isfinite(lower).all():
            raise ValueError("Invalid bound")
        keep = lower <= TOLERANCE+PAD
        ready = keep & (spans.sum(axis=1) <= RADII[d-1])
        counts["visited"] += take
        counts["rejected"] += int((~keep).sum())
        cut = np.full(take, -1, dtype=int)
        wide = np.flatnonzero(keep & ~ready)
        cut[wide] = last[batch[wide], spans[wide].argmax(axis=1)]
        indices = np.flatnonzero(ready)
        limit = cap-counts["cells"]
        if len(indices) > limit:
            counts["open"] += len(indices)-limit
            indices = indices[np.arange(limit)*len(indices)//limit]
        if len(indices):
            probes = probes_in(geo, axes[batch[indices]], bounds[indices])
            for index, probe in zip(indices, probes, strict=True):
                word, ids, final = entries[batch[index]]
                box = tuple(map(tuple, boxes[index].tolist()))
                point = boxes[index].mean(axis=1)
                point[final] = probe
                point = tuple(point.tolist())
                counts["cells"] += 1
                verdict = test_word(arc, word, ids, final, box, point)
                if verdict == -1:
                    counts["collision"] += 1
                elif verdict == 1:
                    path = tuple((j+1, angle) for j, angle in zip(word, point))
                    break
                else:
                    mid = boxes[index].mean(axis=1)
                    available = [i for i, (a, b) in enumerate(box)
                                 if b-a > WIDTH and a < mid[i] < b]
                    if not available:
                        counts["open"] += 1
                        continue
                    def score(i):
                        return (spans[index, final.index(i)] if i in final
                                else .001*(box[i][1]-box[i][0]))
                    cut[index] = max(available, key=score)
        if path:
            # Unprocessed siblings are still open. They need no further split.
            counts["open"] += int(keep.sum())-int(ready.sum())+int((indices > index).sum())
            counts["open"] += int((ready & (cut >= 0)).sum())
            break
        split = np.flatnonzero(cut >= 0)
        counts["split"] += len(split)
        ids = cut[split]
        left = boxes[split]
        right = left.copy()
        rows = np.arange(len(split))
        center = left[rows, ids].mean(axis=1)
        left[rows, ids, 1] = right[rows, ids, 0] = center
        boxes = np.concatenate((left, right))
        queue = np.tile(batch[split], 2)
    if counts["roots"]+counts["split"] != (counts["rejected"]+counts["collision"]
                                             +counts["open"]+bool(path)):
        raise AssertionError("Word queue lost a region")
    return path, counts
