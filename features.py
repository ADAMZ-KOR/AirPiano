"""Air Piano - hand features for the decision layer.

This file turns the 21 hand landmarks into a small vector of numbers
(the "features") that the classifier uses to tell whether the hand is
making a deliberate pinch.

It is used identically for training (on the recorded sessions) and
live (in the application): this guarantees that the model sees the
same quantities in both cases.

Design choices
- All distances are divided by the size of the hand: they hardly depend
  on the distance to the camera any more.
- Changes over time are computed over a fixed duration (0.1 s and
  0.2 s), not over a number of frames: recording and live play do not
  run at the same frame rate.
- The computation is causal: it only uses the past, as in live use.
"""

from collections import deque

import numpy as np

from hand_tracking import INDEX_BASE, INDEX_TIP, LITTLE_BASE, MIDDLE_BASE, THUMB_TIP, WRIST

# Other landmarks used here (MediaPipe Hands numbering).
INDEX_MID = 6
MIDDLE_TIP, RING_BASE, RING_TIP, LITTLE_TIP = 12, 13, 16, 20

NAMES = [
    "pinch",                # thumb-index distance / hand size (the measure used by the thresholds)
    "pinch_var_0.1s",       # change in that measure over 0.1 s (negative = closing)
    "pinch_var_0.2s",       # same over 0.2 s
    "thumb_middle",         # distance thumb tip - middle fingertip
    "thumb_ring",           # distance thumb tip - ring fingertip
    "thumb_little",         # distance thumb tip - little fingertip
    "thumb_index_mid",      # distance thumb tip - middle joint of the index
    "index_extension",      # finger stretched (large) or curled (small)
    "middle_extension",
    "ring_extension",
    "little_extension",
    "palm_width",           # palm width / length: small if the hand is seen side-on
    "thumb_index_depth",    # depth (z) difference between thumb and index
    "palm_depth",           # depth difference between the two edges of the palm (rotated hand)
    "index_speed",          # speed of the index tip, in hand sizes per second
    "wrist_speed",          # speed of the wrist
]


def _distance(points: np.ndarray, a: int, b: int) -> float:
    return float(np.linalg.norm(points[a, :2] - points[b, :2]))


class FeatureExtractor:
    """Computes the feature vector frame after frame."""

    def __init__(self, width: int = 960, height: int = 540, memory: float = 0.5):
        self.width = width
        self.height = height
        self.memory = memory
        self._history = deque()   # (time, pinch, index_xy, wrist_xy)

    def reset(self) -> None:
        """Call when the hand disappears."""
        self._history.clear()

    def _in_the_past(self, time: float):
        """Values interpolated at a past time, or None if the history is too short."""
        h = self._history
        if not h or h[0][0] > time:
            return None
        for (t0, *v0), (t1, *v1) in zip(h, list(h)[1:]):
            if t0 <= time <= t1:
                a = 0.0 if t1 == t0 else (time - t0) / (t1 - t0)
                return [(1 - a) * np.asarray(x0) + a * np.asarray(x1) for x0, x1 in zip(v0, v1)]
        return [np.asarray(x) for x in h[-1][1:]]

    def compute(self, points_norm: np.ndarray, time: float) -> np.ndarray:
        """points_norm: (21, 3) model array (x, y between 0 and 1, relative z). Returns the vector."""
        # Convert to pixels so that distances are the same in both directions.
        p = np.empty((21, 3), dtype=np.float64)
        p[:, 0] = points_norm[:, 0] * self.width
        p[:, 1] = points_norm[:, 1] * self.height
        p[:, 2] = points_norm[:, 2] * self.width   # z is expressed on the width scale

        size = max(_distance(p, WRIST, MIDDLE_BASE), 1e-6)
        pinch = _distance(p, THUMB_TIP, INDEX_TIP) / size

        def extension(tip: int, base: int) -> float:
            return _distance(p, tip, WRIST) / max(_distance(p, base, WRIST), 1e-6)

        # --- Past quantities (0.1 s and 0.2 s earlier) ---
        index_xy, wrist_xy = p[INDEX_TIP, :2].copy(), p[WRIST, :2].copy()
        var_01 = var_02 = index_speed = wrist_speed = 0.0
        past_01 = self._in_the_past(time - 0.1)
        past_02 = self._in_the_past(time - 0.2)
        if past_01 is not None:
            var_01 = pinch - float(past_01[0])
            index_speed = float(np.linalg.norm(index_xy - past_01[1])) / size / 0.1
            wrist_speed = float(np.linalg.norm(wrist_xy - past_01[2])) / size / 0.1
        if past_02 is not None:
            var_02 = pinch - float(past_02[0])

        self._history.append((time, pinch, index_xy, wrist_xy))
        while self._history and self._history[0][0] < time - self.memory:
            self._history.popleft()

        return np.array([
            pinch,
            var_01,
            var_02,
            _distance(p, THUMB_TIP, MIDDLE_TIP) / size,
            _distance(p, THUMB_TIP, RING_TIP) / size,
            _distance(p, THUMB_TIP, LITTLE_TIP) / size,
            _distance(p, THUMB_TIP, INDEX_MID) / size,
            extension(INDEX_TIP, INDEX_BASE),
            extension(MIDDLE_TIP, MIDDLE_BASE),
            extension(RING_TIP, RING_BASE),
            extension(LITTLE_TIP, LITTLE_BASE),
            _distance(p, INDEX_BASE, LITTLE_BASE) / size,
            (p[THUMB_TIP, 2] - p[INDEX_TIP, 2]) / size,
            (p[INDEX_BASE, 2] - p[LITTLE_BASE, 2]) / size,
            index_speed,
            wrist_speed,
        ], dtype=np.float64)


def load_session(path) -> dict:
    """Reads a session file written by collect_data.py.

    Returns a dictionary: name, type, t, slot, hand (0/1), measure, points (N, 21, 3).
    """
    import csv

    with open(path, encoding="utf-8") as file:
        rows = list(csv.DictReader(file))
    n = len(rows)
    points = np.full((n, 21, 3), np.nan)
    for i, row in enumerate(rows):
        if row["hand"] == "1":
            for k in range(21):
                points[i, k] = (float(row[f"x{k}"]), float(row[f"y{k}"]), float(row[f"z{k}"]))
    return {
        "name": str(path).replace("\\", "/").split("/")[-1],
        "type": rows[0]["type"] if rows else "",
        "t": np.array([float(row["t"]) for row in rows]),
        "slot": np.array([int(row["slot"]) for row in rows]),
        "hand": np.array([int(row["hand"]) for row in rows]),
        "measure": np.array([float(row["measure"]) if row["measure"] else np.nan for row in rows]),
        "points": points,
    }


def session_features(session: dict, width: int = 960, height: int = 540) -> np.ndarray:
    """Features for every frame of a session (NaN rows when the hand is absent)."""
    extractor = FeatureExtractor(width, height)
    output = np.full((len(session["t"]), len(NAMES)), np.nan)
    for i, (time, present) in enumerate(zip(session["t"], session["hand"])):
        if present:
            output[i] = extractor.compute(session["points"][i], float(time))
        else:
            extractor.reset()
    return output
