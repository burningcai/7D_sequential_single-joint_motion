"""Subset IK and command-first planning for native serial hinge arms."""
from itertools import combinations
from math import isfinite, pi, sin

import mujoco as mj
import numpy as np

from .baselines import Budget, Exhausted
from .ik import IKSolver, TOLERANCE
from .multi1810 import CachedArc, Endpoint, LIMIT, Schedule, plan as dense_plan


METHODS = ("first64", "guard64", "sparse_direct", "sparse")
PAD = 1e-8  # metres, numerical guard for the native metre-scale models


def small_supports(arm):
    """Relax limits and collisions. Only return masks not excluded by a distance lower bound.

    For i < j, rotating j with all other joints fixed produces a circle.
    For each such point, allow a full turn of i. Distance to that orbit
    is 1-Lipschitz in the point, so an entire cell can be rejected at once.
    """
    p, g = arm.tcp, arm.goal
    if np.linalg.norm(g-p) <= TOLERANCE+PAD:
        return 0, []
    axes, origins = arm.data.xaxis, arm.data.xanchor
    u = p-origins
    radial = u-axes*(axes*u).sum(axis=1)[:, None]
    centers = p-radial
    tangents = np.cross(axes, radial)
    radii = np.linalg.norm(radial, axis=1)
    v = g-origins
    heights = (axes*v).sum(axis=1)
    goal_r = np.linalg.norm(v-heights[:, None]*axes, axis=1)
    single = np.hypot((axes*u).sum(axis=1)-heights, radii-goal_r)
    masks = [(int(i),) for i in np.flatnonzero(single <= TOLERANCE+PAD)]
    lower = 1 if masks else 2
    i, j = np.triu_indices(len(axes), 1)
    # Cover the full distal orbit, even when the joint's real range is smaller.
    n = 32
    i, j = np.repeat(i, n), np.repeat(j, n)
    theta = np.tile((np.arange(n)+.5)*(2*pi/n), len(i)//n)
    half = pi/n
    for depth in range(9):
        if arm.meter is not None:
            arm.meter.tick()
        xyz = centers[j]+radial[j]*np.cos(theta[:, None])+tangents[j]*np.sin(theta[:, None])
        diff = xyz-origins[i]
        h = (diff*axes[i]).sum(axis=1)
        r = np.linalg.norm(diff-h[:, None]*axes[i], axis=1)
        d = np.hypot(h-heights[i], r-goal_r[i])
        keep = d <= TOLERANCE+PAD+2*radii[j]*sin(half/2)
        if not keep.any():
            return (lower if masks else 3), masks
        i, j, theta = i[keep], j[keep], theta[keep]
        if len(i) >= 4096 or depth == 8:
            break  # All unresolved pairs remain candidates.
        half *= .5
        i, j = np.tile(i, 2), np.tile(j, 2)
        theta = np.concatenate((theta-half, theta+half))
    return lower, masks+sorted(set(zip(i.tolist(), j.tolist())))


class SubsetIK(IKSolver):
    """Damped least squares restricted to the selected Jacobian columns."""

    def solve_mask(self, mask, guess):
        arm = self.arm
        self._sync()
        m, d = arm.model, self.data
        ids = np.asarray(mask, dtype=int)
        q = arm.data.qpos.copy()
        lo, hi = m.jnt_range[ids].T
        q[ids] = np.clip(np.deg2rad(guess[ids]), lo, hi)
        goal = arm.goal
        damping = .02**2*np.eye(3)
        best, stalls = float("inf"), 0
        for _ in range(28):
            d.qpos[:] = q
            arm.check_position(d)
            error = goal-d.site_xpos[self.site]
            dist = np.linalg.norm(error)
            if dist <= TOLERANCE:
                if d.ncon:
                    return None
                target = arm.degrees
                target[ids] = np.rad2deg(q[ids]).clip(*arm.limits[ids].T)
                return target
            if dist < best-1e-7:
                best, stalls = dist, 0
            else:
                stalls += 1
                if stalls >= 5:
                    break
            mj.mj_jacSite(m, d, self.jac, None, self.site)
            jac = self.jac[:, ids]
            step = jac.T @ np.linalg.solve(jac @ jac.T+damping, error)
            q[ids] = np.clip(q[ids]+step/max(1., np.max(np.abs(step))/.35), lo, hi)
        return None


class SparseSchedule(Schedule):
    def __init__(self, arc, method, on_update):
        super().__init__(arc, method, on_update)
        self.sparse_attempts = 0
        self.lower = None
        self.sources = {}

    def offer(self, index, q, mask):
        if self.first_target is None:
            self.first_target = q.tolist()
        delta = np.abs(q-self.start)
        if (int(np.count_nonzero(delta > 1e-10)), float(delta.sum())) >= self.key:
            self.pruned += 1
            return
        self.screened += 1
        self.sources[index] = None if mask is None else [j+1 for j in mask]
        p = Endpoint(self.arc, q, lambda e: self.publish(index, q, e))
        if p.screen():
            return
        self.blocked += 1
        if (mask is None or self.method == "sparse") and p.priority() < self.key:
            p.work = p.detours()
            self.pending.append(p)

    def search(self, seed):
        ik = SubsetIK(self.arc.arm)
        rng = np.random.default_rng(seed)
        anchor = next(ik.candidates(rng, attempts=LIMIT), None)
        if anchor is not None:
            self.offer(*anchor, None)
            # Retain the dense frontier when switching to the small supports.
            while not self.events and self.meter.elapsed < .65*self.meter.ms and self.advance():
                pass
        self.lower, small = small_supports(self.arc.arm)
        if self.lower == 0 and np.linalg.norm(self.arc.arm.goal-self.arc.arm.tcp) <= TOLERANCE:
            self.meter.attempts += 1
            self.meter.endpoints += 1
            self.sparse_attempts += 1
            self.offer(self.meter.attempts, self.start, ())
            return "at_goal"
        n = len(self.start)
        guesses = (self.start, anchor[1] if anchor else self.start+rng.normal(0., 45., n))
        data = self.arc.arm.data
        # At the start angle an on-axis terminal joint contributes no position
        # change, even after upstream rotations. Its projected seed can still
        # change the collision geometry, so only skip redundant zero-motion runs.
        terminal = np.linalg.norm(np.cross(data.xaxis[-1], self.arc.arm.tcp-data.xanchor[-1])) < 1e-12
        for k in range(1, n):
            if k > self.key[0]:
                break
            masks = ([m for m in small if len(m) == k] if k < 3
                     else list(combinations(range(n), k)))
            for guess in guesses:
                for mask in masks:
                    if terminal and mask[-1] == n-1 and guess[-1] == self.start[-1]:
                        continue
                    self.meter.tick()
                    self.meter.attempts += 1
                    self.sparse_attempts += 1
                    q = ik.solve_mask(mask, guess)
                    if q is not None:
                        self.meter.endpoints += 1
                        self.offer(self.meter.attempts, q, mask)
            # Try a short detour for the most promising blocked supports before
            # broadening the search. More expensive layers remain resumable.
            if k >= 3:
                for _ in range(3):
                    if not self.advance():
                        break
        while self.advance():
            pass
        for p in sorted(self.pairs, key=lambda x: x.priority()):
            if p.priority() < self.key:
                p.pair_search(*p.pair_args)
        return "finished" if self.first_target is not None else "no_endpoint"


def plan(arc: CachedArc, seed, *, method="sparse", ms=200., fixed_target=None, on_update=None):
    """As in Phase 18.10, events carry their own absolute joint targets in degrees."""
    if method not in METHODS or not isfinite(ms) or ms <= 0:
        raise ValueError("Expected a known method and positive finite deadline")
    if method in ("first64", "guard64") or fixed_target is not None:
        return dense_plan(arc, seed, method=method if fixed_target is None else "first64",
                          ms=ms, fixed_target=fixed_target, on_update=on_update)
    arm = arc.arm
    if arm.meter is not None:
        raise ValueError("An active arm meter cannot be replaced")
    arc.edges.clear()
    meter = arm.meter = Budget(ms=ms)
    try:
        s = SparseSchedule(arc, method, on_update)
        try:
            stop = s.search(seed)
        except Exhausted as exc:
            stop = str(exc)
        finally:
            s.close()
    finally:
        elapsed = meter.elapsed
        arm.meter = None
    first, best = (s.events[0], s.events[-1]) if s.events else (None, None)
    return dict(method=method, events=s.events, ms=elapsed, stop=stop, checks=meter.checks,
                attempts=meter.attempts, endpoints=meter.endpoints, first_target=s.first_target,
                sparse_attempts=s.sparse_attempts, screened=s.screened, blocked=s.blocked,
                pruned=s.pruned, slices=s.slices, lower=s.lower,
                support=s.sources[best["attempt"]] if best else None,
                first_ms=first["ms"] if first else None, target=best["target"] if best else None,
                path=best["path"] if best else None)
