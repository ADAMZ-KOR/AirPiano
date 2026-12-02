"""Air Piano - sound generation and playback.

The seven notes are SYNTHESISED by the program at start-up (no audio
files, hence no licensing question), then kept in memory: when a note
is played, there is nothing left to compute.

Non-blocking playback: an audio stream stays open the whole time. The
audio system regularly calls the _callback() function from its own
thread to ask for the next samples. Playing a note therefore just
changes what this function returns: the video loop never waits for
the sound.

One note at a time: a new note replaces the previous one, with a very
short fade to avoid a "click".

Standalone test (plays the scale, no camera):
    python sound.py
"""

import threading
import time
from typing import Optional

import numpy as np

SAMPLE_RATE = 44100  # samples per second

# Frequencies of the C major scale, octave 4 (A = 440 Hz), in the order of keyboard.NOTES.
FREQUENCIES = [261.63, 293.66, 329.63, 349.23, 392.00, 440.00, 493.88]

NOTE_DURATION = 1.2     # seconds (fixed duration)
FADE_DURATION = 0.015   # fade-out of the replaced note (seconds)


def synthesize_note(frequency: float, duration: float = NOTE_DURATION, volume: float = 0.5) -> np.ndarray:
    """Builds a note: a fundamental plus a few decaying harmonics.

    - Additive synthesis: sum of sine waves at frequencies f, 2f, 3f...
      The harmonics give a richer timbre than a single sine wave.
    - Each harmonic decays exponentially, the higher ones faster:
      this is what suggests a struck string.
    - 5 ms attack and a fade-out at the end, to avoid "clicks".
    """
    n = int(duration * SAMPLE_RATE)
    t = np.arange(n) / SAMPLE_RATE

    wave = np.zeros(n)
    for harmonic, amplitude in [(1, 1.0), (2, 0.5), (3, 0.25), (4, 0.12), (5, 0.06)]:
        decay = np.exp(-t * (2.5 + 0.8 * harmonic))
        wave += amplitude * decay * np.sin(2.0 * np.pi * frequency * harmonic * t)

    wave *= np.minimum(t / 0.005, 1.0)                      # attack
    n_end = int(0.03 * SAMPLE_RATE)
    wave[-n_end:] *= np.linspace(1.0, 0.0, n_end)           # fade-out at the end

    wave *= volume / np.max(np.abs(wave))                   # same level for every note
    return wave.astype(np.float32)


class Synth:
    """Prepares the notes and plays them without blocking the program."""

    def __init__(self, volume: float = 0.5):
        self.notes = [synthesize_note(f, volume=volume) for f in FREQUENCIES]
        self._ramp = np.linspace(1.0, 0.0, int(FADE_DURATION * SAMPLE_RATE),
                                 dtype=np.float32)
        self._lock = threading.Lock()
        self._current: Optional[np.ndarray] = None   # note being played
        self._position = 0
        self._old: Optional[np.ndarray] = None       # previous note, fading out
        self._old_position = 0
        self._ramp_position = 0

        self.active = False
        self.latency_ms: Optional[float] = None      # output latency reported by the system
        self._stream = None
        try:
            import sounddevice  # imported here: the rest of the file can be tested without a sound card

            self._stream = sounddevice.OutputStream(
                samplerate=SAMPLE_RATE, channels=1, dtype="float32",
                blocksize=256, latency="low", callback=self._callback)
            self._stream.start()
            self.latency_ms = float(self._stream.latency) * 1000.0
            self.active = True
        except Exception as error:
            # The piano remains usable without sound (display only).
            print(f"Warning: cannot open the audio output ({error}). No sound.")

    def play(self, index: int) -> None:
        """Starts the requested note (0 = Do ... 6 = Si). Returns immediately."""
        with self._lock:
            if self._current is not None:
                # The current note becomes the "old" one and fades out over 15 ms.
                self._old = self._current
                self._old_position = self._position
                self._ramp_position = 0
            self._current = self.notes[index]
            self._position = 0

    def _mix(self, n: int) -> np.ndarray:
        """Returns the next n samples to send to the speakers."""
        block = np.zeros(n, dtype=np.float32)
        with self._lock:
            if self._current is not None:
                chunk = self._current[self._position:self._position + n]
                block[:len(chunk)] += chunk
                self._position += n
                if self._position >= len(self._current):
                    self._current = None

            if self._old is not None:
                k = min(n, len(self._ramp) - self._ramp_position,
                        len(self._old) - self._old_position)
                if k > 0:
                    block[:k] += (self._old[self._old_position:self._old_position + k]
                                  * self._ramp[self._ramp_position:self._ramp_position + k])
                    self._old_position += k
                    self._ramp_position += k
                if (k <= 0 or self._ramp_position >= len(self._ramp)
                        or self._old_position >= len(self._old)):
                    self._old = None
        return np.clip(block, -1.0, 1.0)

    def _callback(self, output, frames, time_info, status) -> None:
        """Called by the audio system, in its own thread."""
        output[:, 0] = self._mix(frames)

    def close(self) -> None:
        if self._stream is not None:
            self._stream.stop()
            self._stream.close()
            self._stream = None
        self.active = False


if __name__ == "__main__":
    from keyboard import NOTES

    synth = Synth()
    if synth.active:
        print(f"Audio output open (reported latency: {synth.latency_ms:.0f} ms). Scale:")
        for index, name in enumerate(NOTES):
            print(f"  {name}")
            synth.play(index)
            time.sleep(0.5)
        time.sleep(1.0)
    synth.close()
