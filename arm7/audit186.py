"""Check whether any cheaper command count remains possible at one fixed endpoint."""
from types import SimpleNamespace

import numpy as np

from .baselines import Budget, Exhausted
from .exclude15 import verify
from .phase175 import evaluate
from .phase18 import NativeArc, native_model, placed


class ActiveAxes:
    """Run the Phase 15 dyadic verifier in active coordinates, retaining all geometry.

    At most one spare command cannot move a stationary joint out and back.
    Public joint numbers are one-based, as in ArcChecker.
    """

    def __init__(self, arc, goal):
        self.arc = arc
        self.base = arc.arm.data.qpos.copy()
        self.ids = np.flatnonzero(abs(arc.arm.degrees-goal) > 1e-10)
        self.arm = SimpleNamespace(degrees=arc.arm.degrees[self.ids],
                                   limits=arc.arm.limits[self.ids])

    def expand(self, pose):
        q = self.base.copy()
        q[self.ids] = pose
        return q

    def check(self, pose, joint, t):
        return self.arc.check(self.expand(pose), int(self.ids[joint-1])+1, t)

    def _prepare(self, pose, joint):
        return self.arc._prepare(self.expand(pose), int(self.ids[joint-1])+1)

    def _classify(self, *args):
        return self.arc._classify(*args)


def audit(item, target, ms=10000, width=.005):
    arm = placed(item["robot"], item["scene"], item.get("fixed_target"))
    goal = np.asarray(target, float)
    view = ActiveAxes(NativeArc(arm), goal)
    meter = arm.meter = Budget(ms=ms)
    try:
        result = verify(view, goal[view.ids], min_width=width)
        meter.tick()
    except Exhausted:
        result = dict(excluded=False, reason="time")
    finally:
        arm.meter = None
    entry = dict(seed=item["seed"], robot=item["robot"], active_joints=(view.ids+1).tolist(),
                 target=target, width_deg=width, budget_ms=ms, ms=meter.elapsed,
                 checks=meter.checks, **result)
    if not result["excluded"]:
        # A surviving cell alone does not demonstrate that a shorter path exists.
        fixed = dict(item, fixed_target=target)
        entry["warm_4000ms"] = evaluate(fixed, "warm", NativeArc(arm),
                                        native_model(item["robot"], item["scene"]), 4000)
    return entry
