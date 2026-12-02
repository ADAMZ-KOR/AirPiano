"""Air Piano - Step 4: virtual keyboard and key selection.

Goal: show the seven keys, select the one under the index finger
(smoothed position, stabilised selection) and adapt the playing zone
with a short calibration. No sound at this step.

Run (virtual environment activated):
    python steps/step4_keyboard.py
    python steps/step4_keyboard.py --camera 1       # if camera 0 is not the right one

Computer keyboard keys (video window in front):
    c : calibrate (sweep the hand from left to right for 5 seconds)
    r : go back to the default zone
    d : show or hide the skeleton and the raw point
    q or Esc : quit
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# This script lives in steps/: the project modules are in the parent folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from display import (GREEN, RED, YELLOW, draw_cursor, draw_hand, draw_keyboard,
                     write_text, write_text_right)
from camera import Camera, show_camera_help
from keyboard import NOTES, Keyboard
from smoothing import PointFilter
from hand_tracking import INDEX_TIP, HandTracker

WINDOW_NAME = "Air Piano - step 4: keyboard"
ESC_KEY = 27
MAX_FAILURES = 30              # consecutive failed reads before giving up
CALIBRATION_DURATION = 5.0     # seconds
MESSAGE_DURATION = 3.0         # seconds a message stays on screen
CALIBRATION_FILE = Path(__file__).resolve().parent.parent / "calibration.json"


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Virtual keyboard for Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1],
                        help="0 = light model, 1 = full model (default)")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    camera = Camera(args.camera)
    if not camera.is_open():
        show_camera_help(args.camera, "step4_keyboard.py")
        return 1

    tracker = HandTracker(complexity=args.complexity)
    point_filter = PointFilter()
    keyboard = Keyboard()
    if keyboard.load(CALIBRATION_FILE):
        print(f"Calibration reloaded: zone from {keyboard.left:.2f} to {keyboard.right:.2f}.")

    show_details = True
    calibration_end = None      # end time if a calibration is in progress
    calibration_positions = []
    message, message_end = "", 0.0

    # Counters for the final summary.
    num_frames = num_with_hand = num_changes = 0
    previous_key = None

    num_failures = 0
    smoothed_fps = 0.0
    start = time.perf_counter()
    previous_time = start
    width = height = 0

    print("Move your index finger above the keyboard. c: calibrate, r: default zone, "
          "d: details, q: quit.")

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
            now = time.perf_counter()  # time of the frame, used by the smoothing
            height, width = image.shape[:2]

            # --- Hand detection ---
            detected_hand = tracker.detect(image)
            duration_ms = (time.perf_counter() - now) * 1000.0

            # --- Smoothing the index finger and selecting the key ---
            if detected_hand is None:
                point_filter.reset()
                raw_index = index = None
                key = keyboard.update(None)
            else:
                num_with_hand += 1
                raw_index = detected_hand.points[INDEX_TIP]
                index = point_filter.filter(raw_index, now)
                key = keyboard.update(index[0] / width)

            if key is not None and key != previous_key:
                num_changes += 1
            previous_key = key

            # --- Calibration in progress ---
            calibrating = calibration_end is not None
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

            # --- Frame rate ---
            frame_duration = now - previous_time
            previous_time = now
            if frame_duration > 0:
                fps = 1.0 / frame_duration
                smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            # --- Display ---
            if detected_hand is not None and show_details:
                draw_hand(image, detected_hand, thumb_and_index=False)
            draw_keyboard(image, keyboard, None if calibrating else key,
                          dimmed=calibrating)
            if index is not None:
                draw_cursor(image, index, raw_index if show_details else None)

            if detected_hand is None:
                write_text(image, "HAND ABSENT", (15, 40), RED, 1.0)
            else:
                write_text(image, "READY", (15, 40), GREEN, 1.0)

            if calibrating:
                remaining = max(0.0, calibration_end - now)
                write_text(image, f"CALIBRATION: sweep from left to right ({remaining:.0f} s)",
                           (15, 80), YELLOW, 0.8)
            elif now < message_end:
                write_text(image, message, (15, 80), YELLOW, 0.8)
            else:
                write_text(image, "c calibrate   r default zone   d details   q quit",
                           (15, 75), scale=0.55)

            name = NOTES[key] if key is not None and not calibrating else "-"
            write_text_right(image, f"Key: {name}", 40, scale=1.0)
            write_text_right(image, f"{smoothed_fps:4.1f} frames/s  {duration_ms:4.1f} ms", 75,
                             scale=0.55)
            cv2.imshow(WINDOW_NAME, image)

            # --- Computer keyboard ---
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
                message, message_end = "Default zone", time.perf_counter() + MESSAGE_DURATION
            elif code in (ord("d"), ord("D")):
                show_details = not show_details
            # Window closed with the red button.
            if num_frames > 5 and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1:
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C in the Terminal: exit cleanly.
    finally:
        tracker.close()
        camera.close()
        cv2.destroyAllWindows()

    duration = time.perf_counter() - start
    print()
    print("=== Summary ===")
    print(f"Working image         : {width} x {height}")
    print(f"Keyboard zone         : from {keyboard.left:.2f} to {keyboard.right:.2f} of the width")
    print(f"Frames processed      : {num_frames} in {duration:.1f} s")
    if num_frames > 0 and duration > 0:
        print(f"Average rate          : {num_frames / duration:.1f} frames/s")
        print(f"Hand detected         : {num_with_hand} frames out of {num_frames} "
              f"({100.0 * num_with_hand / num_frames:.0f} %)")
        print(f"Key changes           : {num_changes}")
    return 0 if num_frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
