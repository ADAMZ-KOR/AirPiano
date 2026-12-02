"""Air Piano - pinch classifier (live use).

The model is a logistic regression trained by train.py and saved in a
small JSON file. Using it only requires NumPy:

    z = sum of weights x standardised features + bias
    probability = 1 / (1 + exp(-z))

Role in the application: it does not replace the threshold method, it
VALIDATES it. When the thresholds want to trigger a note, the classifier
looks at the shape of the hand at that moment and can refuse (for
example if the hand is closed into a fist). Timing (one note per pinch,
re-arming) is still handled by the state machine.
"""

import json
from pathlib import Path
from typing import Optional

import numpy as np

from features import NAMES


class PinchClassifier:
    def __init__(self, means, stds, weights, bias: float, threshold: float = 0.5):
        self.means = np.asarray(means, dtype=np.float64)
        self.stds = np.asarray(stds, dtype=np.float64)
        self.weights = np.asarray(weights, dtype=np.float64)
        self.bias = float(bias)
        self.threshold = float(threshold)

    @classmethod
    def load(cls, path) -> Optional["PinchClassifier"]:
        """Loads the model. Returns None if it is missing or incompatible."""
        try:
            data = json.loads(Path(path).read_text(encoding="utf-8"))
            if data["features"] != NAMES:
                print("Model ignored: it was trained with different features. "
                      "Run train.py again.")
                return None
            return cls(data["means"], data["stds"], data["weights"], data["bias"],
                       data.get("threshold", 0.5))
        except (OSError, ValueError, KeyError, TypeError):
            return None

    def probability(self, features: np.ndarray) -> float:
        """Probability that the hand is making a deliberate pinch (between 0 and 1)."""
        z = float(np.dot(self.weights, (features - self.means) / self.stds) + self.bias)
        z = min(max(z, -50.0), 50.0)   # avoids numerical overflow in the exponential
        return 1.0 / (1.0 + np.exp(-z))

    def accepts(self, features: np.ndarray) -> bool:
        return self.probability(features) > self.threshold
