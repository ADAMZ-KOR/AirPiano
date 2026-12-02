"""Air Piano - temporal smoothing of positions ("1 euro" filter).

Problem: from one frame to the next, the landmarks returned by the model
jitter by a few pixels, even when the hand is still. Without smoothing,
the selected key can flicker between two neighbours.

A plain low-pass filter forces a trade-off: strong smoothing (stable but
lagging behind movements) or weak smoothing (responsive but jittery).
The "1 euro" filter adapts this setting to the speed:
- slow hand -> low cutoff frequency  -> strong smoothing;
- fast hand -> high cutoff frequency -> little lag.

Reference: G. Casiez, N. Roussel, D. Vogel, "1 € Filter: A Simple
Speed-based Low-pass Filter for Noisy Input in Interactive Systems",
CHI 2012.

Limitation: a slight lag always remains, and the two settings
(min_cutoff, beta) are tuned by trial and error.
"""

import math
from typing import Optional

import numpy as np


def _alpha(cutoff_frequency: float, dt: float) -> float:
    """Alpha coefficient of a first-order low-pass filter, for a time step dt (s)."""
    tau = 1.0 / (2.0 * math.pi * cutoff_frequency)
    return 1.0 / (1.0 + tau / dt)


class OneEuroFilter:
    """"1 euro" filter for a single value (one coordinate)."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.01,
                 derivative_cutoff: float = 1.0):
        # min_cutoff : cutoff frequency (Hz) when the hand is still.
        #              The lower it is, the less jitter, but the more lag.
        # beta       : how much the cutoff rises with speed (here in pixels/s).
        #              The larger it is, the less lag during fast movements.
        self.min_cutoff = min_cutoff
        self.beta = beta
        self.derivative_cutoff = derivative_cutoff
        self.reset()

    def reset(self) -> None:
        self._t_prev: Optional[float] = None
        self._raw_prev = 0.0
        self._value = 0.0
        self._speed = 0.0

    def filter(self, value: float, t: float) -> float:
        """Returns the smoothed value. t is the time of the measurement, in seconds."""
        if self._t_prev is None:
            self._t_prev = t
            self._raw_prev = value
            self._value = value
            self._speed = 0.0
            return value

        dt = t - self._t_prev
        if dt <= 0:
            return self._value
        self._t_prev = t

        # 1. Instantaneous speed, itself smoothed (otherwise it is very noisy).
        raw_speed = (value - self._raw_prev) / dt
        self._raw_prev = value
        a_speed = _alpha(self.derivative_cutoff, dt)
        self._speed = a_speed * raw_speed + (1.0 - a_speed) * self._speed

        # 2. Cutoff frequency adapted to the speed.
        cutoff = self.min_cutoff + self.beta * abs(self._speed)

        # 3. Low-pass on the value.
        a = _alpha(cutoff, dt)
        self._value = a * value + (1.0 - a) * self._value
        return self._value


class PointFilter:
    """"1 euro" filter for an (x, y) point in pixels."""

    def __init__(self, min_cutoff: float = 1.5, beta: float = 0.01):
        self._fx = OneEuroFilter(min_cutoff, beta)
        self._fy = OneEuroFilter(min_cutoff, beta)

    def reset(self) -> None:
        """Call when the hand disappears, so that two separate appearances are not joined."""
        self._fx.reset()
        self._fy.reset()

    def filter(self, point, t: float) -> np.ndarray:
        x = self._fx.filter(float(point[0]), t)
        y = self._fy.filter(float(point[1]), t)
        return np.array([x, y], dtype=np.float32)
