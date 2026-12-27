"""Hints only change initial path generation. Keep Phase 15's bound and fallback."""
from dataclasses import dataclass

import numpy as np

from .propagate15 import Propagation


@dataclass(frozen=True)
class Hint:
    order: tuple = ()
    angle: float | None = None
    timing: tuple | None = None
    path: tuple = ()
    refine: bool = False


def timing(path, move):
    def mask(commands):
        return sum(1 << (i-1) for i, _ in commands)
    return (mask(path[:move["insert"]-1]), 127 ^ mask(path[move["restore"]:]))


def oracle(expert, mode):
    move = expert["move"]
    j = move["joint"]-1
    return Hint(order=(j,), angle=move["angle"] if mode == "angle" else None,
                timing=timing(expert["path"], move) if mode == "timing" else None,
                path=tuple(expert["path"]) if mode == "path" else ())


class Guided(Propagation):
    def __init__(self, *args, advisor=None, **kwargs):
        super().__init__(*args, **kwargs)
        self.advisor = advisor
        self.hint = Hint()
        self.entry_ms = self.exit_ms = None
        self.predict_ms = 0.

    def connectors(self, forward, backward):
        base = super().connectors(forward, backward)
        if not self.hint.order:
            yield from base
            return
        preferred = self.hint.order[0]
        if self.hint.timing:
            s, b = self.hint.timing
            if s in forward and b in backward and not s & ~b and (b ^ s).bit_count() >= 2 and (
                    (b ^ s) & (1 << preferred)):
                yield s, b, preferred
        # Keep every original connector, with stable tie-breaking.
        rank = {j: i for i, j in enumerate(self.hint.order)}
        yield from sorted(base, key=lambda triple: rank.get(triple[2], 7))

    def try_path(self):
        q = self.arm.data.qpos.copy()
        path = self.hint.path
        j = self.hint.order[0]
        steps = [i for i, cmd in enumerate(path) if cmd[0] == j+1]
        if len(steps) != 2 or len(path) != len(self.bits)+1:
            return False
        for joint, t in path:
            if not self.arc.can_execute_from(q, joint, t):
                return False
            q[joint-1] = np.deg2rad(t)
        if not np.allclose(np.rad2deg(q), self.goal, atol=1e-9, rtol=0):
            return False
        x = path[steps[0]][1]
        extra = 2*max(0., min(self.start[j], self.goal[j])-x, x-max(self.start[j], self.goal[j]))
        self.accept(list(path), dict(joint=j+1, angle=x, insert=steps[0]+1,
                                     restore=steps[1]+1, extra_deg=float(extra)))
        return True

    def initial_path(self):
        self.entry_ms = self.meter.elapsed
        try:
            if self.advisor is not None:
                self.hint = self.advisor(self)
                self.predict_ms = self.meter.elapsed-self.entry_ms
                if self.hint.path and self.try_path():
                    return
                if self.hint.angle is not None:
                    j, x = self.hint.order[0], self.hint.angle
                    result = self.layer(self.forward, self.backward, j, x)
                    if result:
                        s, b, mid = result
                        self.accept_bridge(self.forward, self.backward, s, b, j, x, mid)
                        if self.hint.refine and self.move["extra_deg"] > 0:
                            self.refine(self.forward, self.backward, s, b, j, x)
                        return
            super().initial_path()
        finally:
            self.exit_ms = self.meter.elapsed
