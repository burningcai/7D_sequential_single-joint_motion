"""Sequential rest-to-rest commands. Public units: degrees and seconds."""
from dataclasses import dataclass
from math import ceil, copysign, isfinite, radians, sqrt
from numbers import Integral, Real

import mujoco as mj


@dataclass(frozen=True)
class Motion:
    start: float
    end: float
    acceleration: float
    ramp: float
    cruise: float

    @property
    def duration(self):
        return 2*self.ramp+self.cruise

    def sample(self, t):
        """Position and signed speed. Evaluate deceleration backwards from rest."""
        if t <= 0:
            return self.start, 0.
        if t >= self.duration:
            return self.end, 0.
        a = copysign(self.acceleration, self.end-self.start)
        remaining = self.duration-t
        if t < self.ramp:
            return self.start+.5*a*t*t, a*t
        if remaining < self.ramp:
            return self.end-.5*a*remaining**2, a*remaining
        return self.start+a*self.ramp*(t-.5*self.ramp), a*self.ramp


@dataclass(frozen=True)
class Profile:
    speed: float | tuple[float, ...] = 90.
    acceleration: float | tuple[float, ...] = 360.
    delay: float = .05

    def limits(self, n):
        def expand(value):
            values = (value,)*n if isinstance(value, Real) else tuple(value)
            if len(values) != n or any(not isfinite(x) or x <= 0 for x in values):
                raise ValueError("Supply a positive finite value or one per joint")
            return values
        if not isfinite(self.delay) or self.delay < 0:
            raise ValueError("Expected a finite, nonnegative delay per command")
        return tuple(zip(expand(self.speed), expand(self.acceleration)))

    def segments(self, start, path):
        q = list(start)
        limits = self.limits(len(q))
        if not all(map(isfinite, q)):
            raise ValueError("Nonfinite initial position")
        for j, angle in path:
            if (isinstance(j, bool) or not isinstance(j, Integral)
                    or not 1 <= j <= len(q) or not isfinite(angle)):
                raise ValueError("Expected a 1-based joint and a finite absolute angle")
            if angle != q[j-1]:
                yield j, motion(q[j-1], angle, *limits[j-1])
                q[j-1] = angle

    def cost(self, start, path):
        moves = list(self.segments(start, path))
        travel = sum(abs(m.end-m.start) for _, m in moves)
        base = sum(m.duration for _, m in moves)
        return dict(commands=len(moves), rotation_deg=float(travel), motion_s=base,
                    total_s=base+self.delay*len(moves))


def motion(start, end, speed, acceleration):
    distance = abs(end-start)
    ramp = min(sqrt(distance/acceleration), speed/acceleration)
    cruise = max(0., distance/speed-speed/acceleration)
    return Motion(start, end, acceleration, ramp, cruise)


def dominates(a, b):
    """Weak dominance; identical cost vectors need one representative."""
    return all(a[k] <= b[k] for k in ("commands", "rotation_deg", "motion_s"))


def frontier(plans):
    kept = []
    for p in plans:
        if not any(dominates(q, p) for q in kept):
            kept = [q for q in kept if not dominates(p, q)]+[p]
    return sorted(kept, key=lambda q: (q["commands"], q["rotation_deg"], q["motion_s"]))


def envelope(plans):
    """Index and first optimal delay for each supported path, ties prefer fewer commands."""
    best = {}
    for i, p in enumerate(plans):
        n = p["commands"]
        best[n] = min(best.get(n, (float("inf"),)), (p["motion_s"], p["rotation_deg"], i))
    hull = []
    for n in sorted(best, reverse=True):
        base, _, idx = best[n]
        while hull:
            last = plans[hull[-1]["index"]]
            crossing = (base-last["motion_s"])/(last["commands"]-n)
            if crossing > hull[-1]["from_s"]:
                break
            hull.pop()
        hull.append(dict(index=idx, from_s=crossing if hull else 0.))
    return hull


def execute(arm, path, profile, frame=None):
    """Kinematic MuJoCo replay for a prevalidated path, including dwell and exact stops."""
    d, model = arm.data, arm.model
    segments = list(profile.segments(arm.degrees, path))
    for j, m in segments:
        arm._validate(j, m.end)
    start = d.time
    d.qvel[:] = 0.
    for j, m in segments:
        for duration, moving in ((profile.delay, False), (m.duration, True)):
            origin = d.time
            count = ceil(duration/model.opt.timestep)
            for i in range(1, count+1):
                dt = duration if i == count else i*duration/count
                angle, velocity = m.sample(dt if moving else 0.)
                d.qpos[j-1], d.qvel[j-1] = radians(angle), radians(velocity)
                d.time = origin+dt
                mj.mj_forward(model, d)
                if d.ncon:
                    raise ValueError("Contact during timed replay")
                if frame:
                    frame(j, d)
    return d.time-start
