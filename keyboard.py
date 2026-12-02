"""Air Piano - virtual keyboard: geometry, selection and calibration.

This file draws nothing: it only holds the logic, so it can be tested
without a camera or a screen.

Chosen layout
- Seven keys side by side. The key is chosen by the HORIZONTAL position
  of the index finger only: each key is a column. The height of the hand
  is free, which lets the user keep their elbow down and avoids aiming
  at a small target.
- The keyboard does not span the full image width: if the index had to
  reach the border, part of the hand would leave the field of view and
  tracking would be lost. The "active zone" therefore leaves a margin on
  each side; calibration adapts it to where the user sits.

All positions are fractions of the image width
(0 = left border, 1 = right border, after mirroring).
"""

import json
import math
from pathlib import Path
from typing import Optional

import numpy as np

# No accents: OpenCV fonts cannot display them.
NOTES = ["Do", "Re", "Mi", "Fa", "Sol", "La", "Si"]

DEFAULT_LEFT = 0.10
DEFAULT_RIGHT = 0.90
MIN_ZONE_WIDTH = 0.35   # below this, the keys would be too narrow
EDGE_MIN, EDGE_MAX = 0.02, 0.98


class Keyboard:
    def __init__(self, left: float = DEFAULT_LEFT, right: float = DEFAULT_RIGHT,
                 hysteresis_margin: float = 0.15):
        self.num_keys = len(NOTES)
        self.left = left
        self.right = right
        # Hysteresis: to leave a key, the index must go past its boundary by
        # 15 % of a key width. Without it, an index resting on a boundary
        # would make the selection flicker between two keys.
        self.hysteresis_margin = hysteresis_margin
        self.key: Optional[int] = None  # selected key, or None

    # ----- Geometry -----

    def key_bounds(self, index: int) -> tuple:
        """Left and right edges of a key, as a fraction of the image width."""
        key_width = (self.right - self.left) / self.num_keys
        start = self.left + index * key_width
        return start, start + key_width

    def _position_in_keys(self, x: float) -> float:
        """Index position in "key widths": 2.5 = middle of the 3rd key."""
        return (x - self.left) / (self.right - self.left) * self.num_keys

    # ----- Selection -----

    def update(self, x: Optional[float]) -> Optional[int]:
        """Updates the selected key from the position of the index finger.

        x : horizontal position of the index (fraction of the width), or None
            if the hand is absent.
        """
        if x is None:
            self.key = None
            return None

        position = self._position_in_keys(x)
        if self.key is None:
            change = True
        else:
            # Only change if the index has really left the current key.
            change = (position < self.key - self.hysteresis_margin
                      or position > self.key + 1 + self.hysteresis_margin)
        if change:
            # Outside the zone, stay on the edge key.
            self.key = int(min(max(math.floor(position), 0), self.num_keys - 1))
        return self.key

    # ----- Active zone and calibration -----

    def set_zone(self, left: float, right: float) -> bool:
        left = max(EDGE_MIN, left)
        right = min(EDGE_MAX, right)
        if right - left < MIN_ZONE_WIDTH:
            return False
        self.left, self.right = left, right
        self.key = None
        return True

    def default_zone(self) -> None:
        self.set_zone(DEFAULT_LEFT, DEFAULT_RIGHT)

    def calibrate_from_sweep(self, positions: list) -> bool:
        """Sets the zone from the index positions recorded during a left-right sweep.

        The two extremes reached become the CENTRE of the first and last
        keys, so every key can be reached without straining. Returns False
        if the sweep is too short.
        """
        if len(positions) < 10:
            return False
        # Percentiles rather than min/max: a few outliers are ignored.
        x_min, x_max = np.percentile(positions, [2, 98])
        half_key = (x_max - x_min) / (self.num_keys - 1) / 2.0
        return self.set_zone(float(x_min - half_key), float(x_max + half_key))

    # ----- Saving -----

    def save(self, path: Path) -> None:
        data = {"left": round(self.left, 4), "right": round(self.right, 4)}
        Path(path).write_text(json.dumps(data, indent=2), encoding="utf-8")

    def load(self, path: Path) -> bool:
        """Reloads a saved calibration. Returns False if it is missing or invalid."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            return self.set_zone(float(data["left"]), float(data["right"]))
        except (OSError, ValueError, KeyError, TypeError):
            return False
