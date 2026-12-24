"""Motion measurements and optional training costs, in degrees, seconds and metres."""
from dataclasses import dataclass

import mujoco as mj


def motion_flags(previous, joint, change):
    """Count an immediate direction reversal only on the same joint."""
    reverse = previous is not None and previous[0] == joint and previous[1] * change < 0
    return bool(abs(change) < 1.), bool(reverse)


@dataclass(frozen=True)
class MotionCosts:
    # Extra costs on top of the original reward. At 90 deg/s, time and
    # travel are correlated, so they split one 0.30-per-second motion budget.
    command: float = .07
    per_second: float = .15
    per_degree: float = .15 / 90
    micro: float = .12
    reversal: float = .12
    collision: float = 3.
    margin_m: float = .025
    proximity: float = .18

    def penalty(self, degrees, seconds, micro, reverse, success, collision, clearance):
        motion = self.command + self.per_second * seconds + self.per_degree * degrees
        correction = 0. if success else self.micro * micro + self.reversal * reverse
        risk = max(0., 1. - max(0., clearance) / self.margin_m)
        return motion + correction + self.collision * collision + self.proximity * risk


def endpoint_clearance(arm, links, obstacle, margin):
    """Truncated gap at the end of the executed move, for reward shaping only."""
    return min(mj.mj_geomDistance(arm.model, arm.data, g, obstacle, margin, None)
               for g in links)
