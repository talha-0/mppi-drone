"""The course: a walled corridor with pillars and a gate whose doors slide shut.

Everything is seen from above. x is across the corridor, y is along it.
All obstacle queries take a time, so the same code handles static pillars,
moving pillars and the closing gate.
"""
from dataclasses import dataclass, field
import numpy as np

# (x, y, radius, sway amplitude, sway period, phase). Sway is only used when
# the scene is built with moving=True.
PILLARS = [
    (-1.2, 9.0, 1.0, 1.6, 3.2, 0.0),
    (2.6, 13.0, 0.8, 1.2, 2.6, 1.1),
    (-3.2, 17.0, 0.9, 1.0, 3.8, 2.3),
    (0.4, 21.0, 1.1, 1.8, 3.0, 0.7),
    (3.4, 25.0, 0.8, 0.8, 2.4, 3.0),
    (-2.0, 28.0, 1.0, 1.5, 3.4, 4.1),
    (1.6, 33.0, 1.2, 1.7, 2.8, 5.0),
    (-3.5, 36.0, 0.8, 0.9, 3.6, 1.9),
    (-0.6, 40.0, 0.9, 1.6, 2.5, 0.4),
    (3.0, 43.0, 1.0, 1.1, 3.1, 2.8),
    (-2.6, 47.0, 1.1, 1.3, 2.9, 3.6),
    (0.9, 51.0, 0.9, 1.7, 3.3, 5.5),
]


@dataclass
class Scene:
    moving: bool = False
    half_width: float = 5.0        # corridor walls at x = +/- half_width
    gate_y: float = 58.0
    gate_thickness: float = 0.4
    gate_half_open: float = 2.5    # half opening at t = 0
    gate_close_time: float = 14.0  # doors meet in the middle at this time
    drone_radius: float = 0.3
    start: tuple = (0.0, 0.0)
    pillars: np.ndarray = field(default_factory=lambda: np.array(PILLARS))
    _cache: dict = field(default_factory=dict, repr=False)

    def _p(self, xp):
        """The pillar table as an array of the given backend (numpy or cupy)."""
        if xp not in self._cache:
            self._cache[xp] = xp.asarray(self.pillars)
        return self._cache[xp]

    @property
    def goal(self):
        """The point the drone is rewarded for approaching: just past the
        middle of the gate."""
        return (0.0, self.gate_y + 3.0)

    def gate_half_opening(self, t):
        """Half width of the gap between the gate doors at time t."""
        return self.gate_half_open * min(1.0, max(0.0, 1.0 - t / self.gate_close_time))

    def pillar_centers(self, t, xp=np):
        """Pillar centres at time t, shape (P, 2)."""
        p = self._p(xp)
        x = p[:, 0]
        if self.moving:
            x = x + p[:, 3] * xp.sin(2.0 * np.pi * t / p[:, 4] + p[:, 5])
            lim = self.half_width - p[:, 2]   # keep the pillar inside the walls
            x = xp.clip(x, -lim, lim)
        return xp.stack([x, p[:, 1]], axis=1)

    def clearance(self, pos, t, pillar_time=None, xp=np):
        """Distance from the drone's edge to the nearest obstacle surface.

        pos has shape (..., 2). Negative means the drone overlaps something.
        pillar_time lets a caller evaluate the pillars at a different time
        than the gate (used by the "frozen pillars" ablation).
        """
        x, y = pos[..., 0], pos[..., 1]
        r = self.drone_radius
        wall = self.half_width - xp.abs(x) - r
        c = self.pillar_centers(t if pillar_time is None else pillar_time, xp)
        d = xp.hypot(x[..., None] - c[:, 0], y[..., None] - c[:, 1]) - self._p(xp)[:, 2] - r
        pillar = d.min(axis=-1)
        gate = xp.maximum(xp.abs(y - self.gate_y) - self.gate_thickness / 2.0,
                          self.gate_half_opening(t) - xp.abs(x)) - r
        return xp.minimum(xp.minimum(wall, pillar), gate)
