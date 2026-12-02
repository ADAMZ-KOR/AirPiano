"""Air Piano - thumb-index pinch recognition and the decision to play.

Three parts, deliberately kept separate:

1. measure_pinch()  : a MEASUREMENT on one frame (normalised distance).
2. PinchDetector    : the DECISION over time (one note per pinch),
   as a state machine with two thresholds.
3. SelectionMemory  : recovers the key targeted just BEFORE the gesture,
   because pinching moves the tip of the index finger.

This file depends on neither the camera nor the screen: it can be tested on its own.
"""

from collections import deque
from typing import Optional

import numpy as np

from hand_tracking import INDEX_TIP, MIDDLE_BASE, THUMB_TIP, WRIST, Hand

# States of the state machine.
STATE_ABSENT = "absent"     # no hand in the image
STATE_WAITING = "waiting"   # hand present but not yet seen open: nothing can be played
STATE_READY = "ready"       # hand open: a pinch will play a note
STATE_PINCHED = "pinched"   # pinch in progress: must release before playing again

# Settings obtained by replaying two real sessions (logs of 25 November 2026):
# - with the fingers together, the measure is 0.09 to 0.22;
# - between two close notes, the hand often only reopens to 0.30-0.40:
#   with an open threshold of 0.40, some pinches were missed;
# - during a held pinch, the measure sometimes rises to 0.31-0.36 for a
#   single frame: with a 0.32 threshold and no confirmation, this created duplicate notes.
# Hence a low open threshold (0.32) that must be CONFIRMED over time.
DEFAULT_CLOSE_THRESHOLD = 0.25
DEFAULT_OPEN_THRESHOLD = 0.32
DEFAULT_CLEAR_OPEN_THRESHOLD = 0.45   # above this, reopening is accepted immediately
DEFAULT_OPEN_DURATION = 0.05          # otherwise it must last at least 50 ms


def measure_pinch(hand: Hand) -> float:
    """Thumb-index distance divided by the size of the hand.

    - Distance: between the thumb tip and the index tip, in pixels.
    - Hand size: distance from the wrist to the base of the middle finger.
      Both distances grow together as the hand approaches the camera, so
      their ratio hardly depends on the distance to the camera any more.

    Measured reference values: 0.1 to 0.2 with the fingers together, about
    0.5 with thumb and index close (playing posture), 1 with the hand wide open.

    Limitations: the measurement is made in the image (2D). If the hand tilts
    towards the camera, the palm looks shorter and the ratio increases; if
    the thumb and index are aligned with the camera, they look joined.
    """
    points = hand.points
    size = float(np.linalg.norm(points[MIDDLE_BASE] - points[WRIST]))
    if size < 1e-6:
        return float("inf")
    distance = float(np.linalg.norm(points[THUMB_TIP] - points[INDEX_TIP]))
    return distance / size


class PinchDetector:
    """Turns the frame-by-frame measure into "play a note" events.

    Rules:
    - A note is triggered on the READY -> PINCHED transition, so only once
      per pinch: keeping the fingers together does not replay anything.
    - Two thresholds (hysteresis): the measure must drop below close_threshold
      to pinch, then rise above open_threshold to release.
      In between, the state does not change.
    - Debouncing on reopening: to re-arm, the measure must stay above
      open_threshold for open_duration seconds, or jump straight above
      clear_open_threshold. A brief, small rise during a held pinch
      therefore does not produce a second note.
      The duration is in seconds, not frames, so that the behaviour does
      not depend on the camera frame rate.
    - A hand that appears (or reappears) never plays: it goes through
      WAITING and must first be seen open.
    - closing_frames: number of consecutive frames required to confirm
      a pinch. 1 = immediate reaction; 2 filters out a single outlier
      measurement, at the cost of one frame of delay.
    """

    def __init__(self, close_threshold: float = DEFAULT_CLOSE_THRESHOLD,
                 open_threshold: float = DEFAULT_OPEN_THRESHOLD,
                 closing_frames: int = 1,
                 open_duration: float = DEFAULT_OPEN_DURATION,
                 clear_open_threshold: float = DEFAULT_CLEAR_OPEN_THRESHOLD):
        if not close_threshold < open_threshold:
            raise ValueError("The close threshold must be lower than the open threshold.")
        self.close_threshold = close_threshold
        self.open_threshold = open_threshold
        self.clear_open_threshold = max(clear_open_threshold, open_threshold)
        self.open_duration = max(0.0, open_duration)
        self.closing_frames = max(1, closing_frames)
        self.state = STATE_ABSENT
        self._count = 0                              # consecutive frames below the close threshold
        self._open_start: Optional[float] = None     # time when the measure went back above the threshold

    def update(self, measure: Optional[float], time: float) -> bool:
        """Call on every frame. Returns True at the moment a note must be played.

        measure : result of measure_pinch(), or None if the hand is absent.
        time    : time of the frame, in seconds.
        """
        if measure is None:
            self.state = STATE_ABSENT
            self._count = 0
            self._open_start = None
            return False

        if self.state == STATE_ABSENT:
            self.state = STATE_WAITING
            self._count = 0
            self._open_start = None
            # Carry on: if the hand is already open, it is ready straight away.

        if self.state == STATE_READY:
            if measure < self.close_threshold:
                self._count += 1
                if self._count >= self.closing_frames:
                    self.state = STATE_PINCHED
                    self._count = 0
                    self._open_start = None
                    return True
            else:
                self._count = 0
            return False

        # STATE_WAITING or STATE_PINCHED: wait for the hand to open.
        if measure > self.open_threshold:
            if self._open_start is None:
                self._open_start = time
            if (self.state == STATE_WAITING
                    or measure > self.clear_open_threshold
                    or time - self._open_start >= self.open_duration):
                self.state = STATE_READY
                self._open_start = None
        else:
            self._open_start = None
        return False


class SelectionMemory:
    """Keeps the recent history of selected keys.

    Why: during the pinch, the index tip moves down towards the thumb and
    can slide onto the neighbouring key. When a note is triggered, we
    therefore play the key that was selected a short moment BEFORE the gesture.

    This delay is a compromise: too short, and the index slide still
    gets through; too long, and pinching right after arriving on a key
    plays the previous key.
    """

    def __init__(self, duration: float = 1.0):
        self.duration = duration
        self._history = deque()  # (time, key index) pairs

    def clear(self) -> None:
        self._history.clear()

    def add(self, time: float, key: Optional[int]) -> None:
        if key is None:
            return
        self._history.append((time, key))
        while self._history and self._history[0][0] < time - self.duration:
            self._history.popleft()

    def key_at(self, time: float) -> Optional[int]:
        """Key that was selected at the given time (or the oldest one known)."""
        if not self._history:
            return None
        result = self._history[0][1]
        for t, key in self._history:
            if t > time:
                break
            result = key
        return result
