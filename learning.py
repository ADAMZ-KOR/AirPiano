"""Air Piano - learning mode: melodies and exercise tracking.

This file only holds the logic (no drawing, no sound): it can be tested
on its own.

Rules of the first version:
- only the SEQUENCE of notes is assessed, not the rhythm;
- a correct note moves forward in the melody;
- a wrong note counts as an error and does not move forward;
- the timer starts at the first note played and stops at the last correct note.
"""

from typing import Optional

from keyboard import NOTES

# Three traditional or classical tunes, in the public domain, that only use
# the seven notes of the keyboard. Names without accents (OpenCV display).
MELODIES = [
    ("Au clair de la lune", "Do Do Do Re Mi Re Do Mi Re Re Do"),
    ("Ode a la joie", "Mi Mi Fa Sol Sol Fa Mi Re Do Do Re Mi Mi Re Re"),
    ("Frere Jacques", "Do Re Mi Do Do Re Mi Do Mi Fa Sol Mi Fa Sol"),
]

CORRECT = "correct"
WRONG = "wrong"
IGNORED = "ignored"   # note played after the exercise has already finished


class Exercise:
    """A melody in progress: how far along, how many errors, how long."""

    def __init__(self, number: int):
        """number: 0, 1 or 2 (index in MELODIES)."""
        self.number = number
        self.name, sequence = MELODIES[number]
        self.notes = [NOTES.index(name) for name in sequence.split()]
        self.position = 0                       # number of correct notes already played
        self.errors = 0
        self._start: Optional[float] = None     # time of the first note played
        self._end: Optional[float] = None       # time of the last correct note

    @property
    def finished(self) -> bool:
        return self.position >= len(self.notes)

    @property
    def correct_count(self) -> int:
        return self.position

    def expected_note(self) -> Optional[int]:
        """Index of the next key to play, or None if the melody is finished."""
        return None if self.finished else self.notes[self.position]

    def play(self, key: int, time: float) -> str:
        """Records a played note and tells whether it was correct."""
        if self.finished:
            return IGNORED
        if self._start is None:
            self._start = time
        if key == self.notes[self.position]:
            self.position += 1
            if self.finished:
                self._end = time
            return CORRECT
        self.errors += 1
        return WRONG

    def duration(self, time: float) -> float:
        """Duration of the exercise in seconds (frozen once the melody is finished)."""
        if self._start is None:
            return 0.0
        end = self._end if self._end is not None else time
        return max(0.0, end - self._start)

    def summary(self, time: float) -> str:
        return (f"{self.name}: {self.correct_count} correct notes out of {len(self.notes)}, "
                f"{self.errors} error(s), {self.duration(time):.1f} s")
