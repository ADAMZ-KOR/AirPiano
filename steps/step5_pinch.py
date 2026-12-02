"""Air Piano - Step 5: pinch recognition.

Goal: trigger exactly one "note" event per thumb-index pinch, on the
key aimed at just before the gesture. No sound at this step: the played
key turns green and is printed in the Terminal.

Run (virtual environment activated):
    python steps/step5_pinch.py
    python steps/step5_pinch.py --close 0.22 --open 0.38   # try other thresholds
    python steps/step5_pinch.py --camera 1

Computer keyboard keys (video window in front):
    c : calibrate (sweep the hand from left to right for 5 seconds)
    r : go back to the default zone
    d : show or hide the skeleton, the raw point and the curve
    q or Esc : quit

Each run records a log in the "logs" folder (one line per frame):
it is used to tune the thresholds on real measurements.
"""

import argparse
import csv
import sys
import time
from collections import deque
from datetime import datetime
from pathlib import Path

import cv2
import numpy as np

# This script lives in steps/: the project modules are in the parent folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from display import (GREEN, RED, YELLOW, draw_curve, draw_cursor, draw_hand, draw_keyboard,
                     write_text, write_text_right)
from camera import Camera, show_camera_help
from keyboard import NOTES, Keyboard
from smoothing import PointFilter
from pinch import (STATE_ABSENT, STATE_PINCHED, STATE_READY, STATE_WAITING,
                   DEFAULT_CLOSE_THRESHOLD, DEFAULT_OPEN_THRESHOLD, PinchDetector,
                   SelectionMemory, measure_pinch)
from hand_tracking import INDEX_TIP, HandTracker

WINDOW_NAME = "Air Piano - step 5: pinch"
ESC_KEY = 27
MAX_FAILURES = 30              # consecutive failed reads before giving up
CALIBRATION_DURATION = 5.0     # seconds
MESSAGE_DURATION = 3.0         # seconds a message stays on screen
FLASH_DURATION = 0.30          # minimum display time of the played key (s)
SELECTION_DELAY = 0.20         # the key selected 0.2 s before the pinch is played
CURVE_POINTS = 60              # length of the displayed curve (in frames)
BASE_DIR = Path(__file__).resolve().parent.parent
CALIBRATION_FILE = BASE_DIR / "calibration.json"
LOGS_DIR = BASE_DIR / "logs"

STATE_TEXTS = {
    STATE_ABSENT: ("HAND ABSENT", RED),
    STATE_WAITING: ("OPEN YOUR HAND", YELLOW),
    STATE_READY: ("READY", GREEN),
    STATE_PINCHED: ("PINCH DETECTED", YELLOW),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Pinch recognition for Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1],
                        help="0 = light model, 1 = full model (default)")
    parser.add_argument("--close", type=float, default=DEFAULT_CLOSE_THRESHOLD,
                        help=f"closing threshold (default {DEFAULT_CLOSE_THRESHOLD})")
    parser.add_argument("--open", type=float, default=DEFAULT_OPEN_THRESHOLD,
                        help=f"opening threshold (default {DEFAULT_OPEN_THRESHOLD})")
    parser.add_argument("--closing-frames", type=int, default=1,
                        help="consecutive frames required to validate a pinch (default 1)")
    parser.add_argument("--no-log", action="store_true", help="do not record a log")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if not args.close < args.open:
        print("The closing threshold must be lower than the opening threshold.")
        return 1

    camera = Camera(args.camera)
    if not camera.is_open():
        show_camera_help(args.camera, "step5_pinch.py")
        return 1

    tracker = HandTracker(complexity=args.complexity)
    point_filter = PointFilter()
    keyboard = Keyboard()
    keyboard.load(CALIBRATION_FILE)
    detector = PinchDetector(args.close, args.open,
                             closing_frames=args.closing_frames)
    memory = SelectionMemory()

    # Log: one line per frame.
    log_file = log = None
    log_path = None
    if not args.no_log:
        LOGS_DIR.mkdir(exist_ok=True)
        log_path = LOGS_DIR / f"step5_{datetime.now():%Y%m%d_%H%M%S}.csv"
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log = csv.writer(log_file)
        log.writerow(["t", "hand", "measure", "state", "key", "x_raw", "x_smooth", "y_smooth",
                      "trigger", "key_played"])

    show_details = True
    calibration_end = None
    calibration_positions = []
    message, message_end = "", 0.0
    played_key = None              # last triggered key
    flash_end = 0.0
    curve = deque(maxlen=CURVE_POINTS)

    # Counters for the final summary.
    num_frames = num_with_hand = 0
    measures = []                  # all measures (hand present)
    played_notes = []              # names of the triggered notes
    pinch_minimums = []            # lowest measure reached during each pinch
    current_minimum = None

    num_failures = 0
    smoothed_fps = 0.0
    start = time.perf_counter()
    previous_time = start
    width = height = 0

    print("Aim at a key with your index finger, then pinch thumb and index to play it.")
    print("c: calibrate, r: default zone, d: details, q: quit.")

    try:
        while True:
            image = camera.read()
            if image is None:
                num_failures += 1
                if num_failures >= MAX_FAILURES:
                    print("The camera no longer returns frames. Stopping.")
                    break
                continue
            num_failures = 0
            num_frames += 1
            now = time.perf_counter()
            height, width = image.shape[:2]
            calibrating = calibration_end is not None

            # --- 1. Hand detection ---
            detected_hand = tracker.detect(image)
            duration_ms = (time.perf_counter() - now) * 1000.0

            # --- 2. Pinch measure and decision ---
            if detected_hand is None:
                measure = None
                point_filter.reset()
                memory.clear()
                raw_index = index = None
            else:
                num_with_hand += 1
                measure = measure_pinch(detected_hand)
                measures.append(measure)
                raw_index = detected_hand.points[INDEX_TIP]
                index = point_filter.filter(raw_index, now)
            curve.append(measure)

            # Nothing is played during calibration.
            trigger = detector.update(measure, now) and not calibrating

            # --- 3. Key selection ---
            # During a pinch, the selection is frozen: the index finger moves because
            # of the gesture itself, not because the user is changing key.
            if index is None:
                key = keyboard.update(None)
            elif detector.state == STATE_PINCHED:
                key = keyboard.key
            else:
                key = keyboard.update(float(index[0]) / width)
                memory.add(now, key)

            # --- 4. "Note" event ---
            if trigger:
                # Key aimed at just before the gesture; otherwise, the current key.
                played_key = memory.key_at(now - SELECTION_DELAY)
                if played_key is None:
                    played_key = key
                if played_key is not None:
                    flash_end = now + FLASH_DURATION
                    played_notes.append(NOTES[played_key])
                    print(f"  note {len(played_notes):3d} : {NOTES[played_key]:<3} "
                          f"(t = {now - start:6.2f} s, measure = {measure:.2f})")

            # Track the minimum reached during each pinch (to tune the thresholds).
            if detector.state == STATE_PINCHED and measure is not None:
                current_minimum = measure if current_minimum is None else min(current_minimum, measure)
            elif current_minimum is not None:
                pinch_minimums.append(current_minimum)
                current_minimum = None

            # --- 5. Calibration in progress ---
            if calibrating:
                if index is not None:
                    calibration_positions.append(float(index[0]) / width)
                if now >= calibration_end:
                    if keyboard.calibrate_from_sweep(calibration_positions):
                        keyboard.save(CALIBRATION_FILE)
                        message = "Calibration saved"
                    else:
                        message = "Calibration rejected: sweep too short"
                    message_end = now + MESSAGE_DURATION
                    calibration_end = None
                    calibrating = False
                    memory.clear()

            # --- 6. Log ---
            if log is not None:
                log.writerow([
                    f"{now - start:.4f}",
                    0 if detected_hand is None else 1,
                    "" if measure is None else f"{measure:.4f}",
                    detector.state,
                    "" if key is None else key,
                    "" if raw_index is None else f"{float(raw_index[0]):.1f}",
                    "" if index is None else f"{float(index[0]):.1f}",
                    "" if index is None else f"{float(index[1]):.1f}",
                    1 if trigger else 0,
                    played_key if trigger and played_key is not None else "",
                ])

            # --- 7. Frame rate ---
            frame_duration = now - previous_time
            previous_time = now
            if frame_duration > 0:
                fps = 1.0 / frame_duration
                smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            # --- 8. Display ---
            green_key = None
            if played_key is not None and (detector.state == STATE_PINCHED or now < flash_end):
                green_key = played_key

            if detected_hand is not None and show_details:
                draw_hand(image, detected_hand, thumb_and_index=True)
            draw_keyboard(image, keyboard, None if calibrating else key,
                          played_key=None if calibrating else green_key,
                          dimmed=calibrating)
            if index is not None:
                draw_cursor(image, index, raw_index if show_details else None)

            state_text, state_colour = STATE_TEXTS[detector.state]
            write_text(image, state_text, (15, 40), state_colour, 1.0)

            if calibrating:
                remaining = max(0.0, calibration_end - now)
                write_text(image, f"CALIBRATION: sweep from left to right ({remaining:.0f} s)",
                           (15, 80), YELLOW, 0.8)
            elif now < message_end:
                write_text(image, message, (15, 80), YELLOW, 0.8)
            else:
                write_text(image, "c calibrate   r default zone   d details   q quit",
                           (15, 75), scale=0.55)

            if show_details:
                draw_curve(image, curve, detector.close_threshold, detector.open_threshold)
                measure_text = "-" if measure is None else f"{measure:.2f}"
                write_text(image, f"pinch {measure_text}", (15, 208), scale=0.55)

            name = NOTES[key] if key is not None and not calibrating else "-"
            write_text_right(image, f"Key: {name}", 40, scale=1.0)
            write_text_right(image, f"Notes played: {len(played_notes)}", 75, scale=0.7)
            write_text_right(image, f"{smoothed_fps:4.1f} frames/s  {duration_ms:4.1f} ms", 105,
                             scale=0.55)
            cv2.imshow(WINDOW_NAME, image)

            # --- 9. Computer keyboard ---
            code = cv2.waitKey(1) & 0xFF
            if code in (ord("q"), ord("Q"), ESC_KEY):
                break
            if code in (ord("c"), ord("C")) and not calibrating:
                calibration_positions = []
                calibration_end = time.perf_counter() + CALIBRATION_DURATION
            elif code in (ord("r"), ord("R")):
                keyboard.default_zone()
                keyboard.save(CALIBRATION_FILE)
                calibration_end = None
                memory.clear()
                message, message_end = "Default zone", time.perf_counter() + MESSAGE_DURATION
            elif code in (ord("d"), ord("D")):
                show_details = not show_details
            if num_frames > 5 and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C in the Terminal: exit cleanly.
    finally:
        tracker.close()
        camera.close()
        cv2.destroyAllWindows()
        if log_file is not None:
            log_file.close()

    if current_minimum is not None:
        pinch_minimums.append(current_minimum)

    duration = time.perf_counter() - start
    print()
    print("=== Summary ===")
    print(f"Thresholds            : close {detector.close_threshold:.2f}, "
          f"open {detector.open_threshold:.2f}, "
          f"validation over {detector.closing_frames} frame(s)")
    print(f"Keyboard zone         : from {keyboard.left:.2f} to {keyboard.right:.2f} of the width")
    print(f"Frames processed      : {num_frames} in {duration:.1f} s")
    if num_frames > 0 and duration > 0:
        print(f"Average rate          : {num_frames / duration:.1f} frames/s")
        print(f"Hand detected         : {num_with_hand} frames out of {num_frames} "
              f"({100.0 * num_with_hand / num_frames:.0f} %)")
    print(f"Notes triggered       : {len(played_notes)}")
    if played_notes:
        print(f"Sequence played       : {' '.join(played_notes)}")
    if measures:
        c5, c25, c50, c75, c95 = np.percentile(measures, [5, 25, 50, 75, 95])
        print(f"Pinch measure         : percentiles 5/25/50/75/95 = "
              f"{c5:.2f} / {c25:.2f} / {c50:.2f} / {c75:.2f} / {c95:.2f}")
    if pinch_minimums:
        print(f"Minimum per pinch     : median {np.median(pinch_minimums):.2f}, "
              f"loosest {max(pinch_minimums):.2f}")
    if log_path is not None:
        print(f"Log saved             : {log_path}")
    return 0 if num_frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
