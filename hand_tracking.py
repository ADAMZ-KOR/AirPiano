"""Air Piano - hand landmark detection and tracking.

We use Google's pretrained "MediaPipe Hands" model, which ships inside
the mediapipe package: nothing to download, and everything works
offline.

It chains two neural networks:
1. a palm detector, which searches for the hand in the whole image;
2. a landmark model, which places 21 keypoints in the region found.

In video mode, the palm detector only runs when the hand is lost: as
long as tracking holds, the hand region is derived from the landmarks
of the previous frame. This is what makes processing fast enough for
real time on a CPU.
"""

from dataclasses import dataclass
from typing import Optional

import cv2
import mediapipe as mp
import numpy as np

# Indices of the landmarks used in the project (MediaPipe Hands numbering).
WRIST = 0
THUMB_TIP = 4
INDEX_BASE = 5
INDEX_TIP = 8
MIDDLE_BASE = 9
LITTLE_BASE = 17

NUM_POINTS = 21

# Segments drawn between landmarks to render the hand skeleton.
CONNECTIONS = [
    (0, 1), (1, 2), (2, 3), (3, 4),          # thumb
    (0, 5), (5, 6), (6, 7), (7, 8),          # index
    (5, 9), (9, 10), (10, 11), (11, 12),     # middle
    (9, 13), (13, 14), (14, 15), (15, 16),   # ring
    (13, 17), (17, 18), (18, 19), (19, 20),  # little
    (0, 17),                                 # edge of the palm
]


@dataclass
class Hand:
    """A hand detected in an image.

    points      : (21, 2) array, positions in pixels in the working image.
                  A point may lie outside the image if the hand is cut by the border.
    points_norm : (21, 3) array, raw model output: x and y between 0 and 1,
                  z = depth relative to the wrist (unitless, not very accurate).
    """

    points: np.ndarray
    points_norm: np.ndarray


class HandTracker:
    """Detects a single hand, frame after frame."""

    def __init__(self, complexity: int = 1, detection_confidence: float = 0.5,
                 tracking_confidence: float = 0.5):
        # complexity: 0 = light model (faster), 1 = full model (more accurate).
        self._model = mp.solutions.hands.Hands(
            static_image_mode=False,  # video mode: tracking from one frame to the next
            max_num_hands=1,          # project scope: a single hand
            model_complexity=complexity,
            min_detection_confidence=detection_confidence,
            min_tracking_confidence=tracking_confidence,
        )

    def detect(self, image_bgr: np.ndarray) -> Optional[Hand]:
        """Returns the hand found in the image, or None if there is none."""
        # OpenCV stores colours in B, G, R order; the model expects R, G, B.
        image_rgb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2RGB)
        image_rgb.flags.writeable = False  # avoids a needless copy inside MediaPipe
        result = self._model.process(image_rgb)

        if not result.multi_hand_landmarks:
            return None

        landmarks = result.multi_hand_landmarks[0].landmark
        points_norm = np.array([[p.x, p.y, p.z] for p in landmarks], dtype=np.float32)

        height, width = image_bgr.shape[:2]
        points = points_norm[:, :2] * np.array([width, height], dtype=np.float32)
        return Hand(points=points, points_norm=points_norm)

    def close(self) -> None:
        self._model.close()
