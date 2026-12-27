"""Ordered absolute-angle commands. Public units are degrees, seconds and metres."""
from collections.abc import Callable, Iterable
from numbers import Integral
from pathlib import Path

import mujoco as mj
import numpy as np

MODEL = Path(__file__).with_name("arm.xml")
Command = tuple[int, float]
Frame = Callable[[int, mj.MjData], None]


class Collision(RuntimeError):
    """Motion stopped at the last sampled collision-free pose."""


class Arm:
    """Ideal position controller. Inactive joint coordinates are held exactly."""

    def __init__(self, speed: float = 90.0, *, model=None, home=None):
        if not np.isfinite(speed) or not 0 < speed <= 100:
            raise ValueError("speed must be in (0, 100] deg/s")
        self.model = mj.MjModel.from_xml_path(str(MODEL)) if model is None else model
        self.data = mj.MjData(self.model)
        self._probe = mj.MjData(self.model)
        self.meter = None
        self.speed = speed
        self.limits = np.rad2deg(self.model.jnt_range)
        self._tcp = self.model.site("tcp").id
        self._goal = int(self.model.body("goal").mocapid[0])
        self._ball = int(self.model.body("obstacle").mocapid[0])
        self.home = np.zeros(self.model.nq) if home is None else np.array(home, float)
        self.reset()

    @property
    def degrees(self):
        return np.rad2deg(self.data.qpos)

    @property
    def tcp(self):
        return self.data.site_xpos[self._tcp].copy()

    @property
    def obstacle(self):
        return self.data.mocap_pos[self._ball].copy()

    @property
    def goal(self):
        return self.data.mocap_pos[self._goal].copy()

    def _validate_joint(self, joint):
        if isinstance(joint, bool) or not isinstance(joint, Integral) or not 1 <= joint <= self.model.nq:
            raise ValueError(f"Joint index must be 1..{self.model.nq}, got {joint}")

    def _validate(self, joint, target):
        self._validate_joint(joint)
        lo, hi = self.limits[joint - 1]
        if not np.isfinite(target) or not lo <= target <= hi:
            raise ValueError(f"J{joint}: {target} outside [{lo:g}, {hi:g}] degrees")

    def reset(self, angles=None, goal=(0, 0, -2), obstacle=(0, 0, -3)):
        if angles is None:
            angles = self.home
        if np.shape(angles) != (self.model.nq,):
            raise ValueError(f"Expected {self.model.nq} joint angles")
        for joint, value in enumerate(angles, 1):
            self._validate(joint, value)
        for xyz in (goal, obstacle):
            if np.shape(xyz) != (3,) or not np.isfinite(xyz).all():
                raise ValueError("Expected finite xyz coordinates")
        mj.mj_resetData(self.model, self.data)
        self.data.qpos[:] = np.deg2rad(angles)
        self.data.mocap_pos[self._goal] = goal
        self.data.mocap_pos[self._ball] = obstacle
        mj.mj_forward(self.model, self.data)
        if self.data.ncon:
            raise Collision("Initial configuration in contact")

    def _segment(self, joint, target):
        start = self.data.qpos[joint - 1]
        end = np.deg2rad(target)
        return start, end, self._count(start, end)

    def check_position(self, data):
        """Run a contact query, optionally charging the active planner's budget."""
        if self.meter is not None:
            self.meter.check()
        mj.mj_fwdPosition(self.model, data)

    def _count(self, start, end):
        step = np.deg2rad(self.speed * self.model.opt.timestep)
        return int(np.ceil(abs(end - start) / step))

    @staticmethod
    def _samples(start, end, count):
        for k in range(1, count + 1):
            yield end if k == count else start + (end - start) * k / count

    def can_execute(self, joint: int, target: float) -> bool:
        """Check the same samples as execute(), without changing the live state."""
        return self.can_execute_from(self.data.qpos, joint, target)

    def can_execute_from(self, qpos, joint: int, target: float) -> bool:
        """Probe one command from a hypothetical MuJoCo pose (qpos in radians)."""
        self._validate(joint, target)
        probe = self._probe
        probe.qpos[:] = qpos
        probe.mocap_pos[:] = self.data.mocap_pos
        probe.mocap_quat[:] = self.data.mocap_quat
        start, end = qpos[joint-1], np.deg2rad(target)
        for angle in self._samples(start, end, self._count(start, end)):
            probe.qpos[joint - 1] = angle
            self.check_position(probe)
            if probe.ncon:
                return False
        return True

    def execute(self, commands: Iterable[Command], on_frame: Frame | None = None):
        # Check the entire queue before moving, including repeated joints.
        queue = list(commands)
        for joint, target in queue:
            self._validate(joint, target)
        m, d = self.model, self.data
        dt = m.opt.timestep
        for joint, target in queue:
            i = joint - 1
            start, end, count = self._segment(joint, target)
            if not count:
                continue
            try:
                d.qvel[i] = (end - start) / (count * dt)
                for angle in self._samples(start, end, count):
                    previous = d.qpos[i]
                    d.qpos[i] = angle
                    self.check_position(d)
                    if d.ncon:
                        a, b = d.contact[0].geom
                        message = f"J{joint}: {m.geom(a).name} touches {m.geom(b).name}"
                        d.qpos[i] = previous
                        raise Collision(message)
                    d.time += dt
                    if on_frame:
                        on_frame(joint, d)
            finally:
                d.qvel[i] = 0.0
                mj.mj_forward(m, d)
