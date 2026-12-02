"""Air Piano - Step 3: detecting and displaying the hand landmarks.

Goal: show the 21 hand landmarks live, the "hand absent" or "ready"
state, and measure the processing cost.

Run (virtual environment activated):
    python steps/step3_hand_landmarks.py
    python steps/step3_hand_landmarks.py --complexity 0   # light model, for comparison
    python steps/step3_hand_landmarks.py --camera 1       # if camera 0 is not the right one

To quit: q or Esc key (the video window must be in front).
"""

import argparse
import sys
import time
from pathlib import Path

import cv2

# This script lives in steps/: the project modules are in the parent folder.
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from display import GREEN, RED, draw_hand, write_text
from camera import Camera, show_camera_help
from hand_tracking import HandTracker

WINDOW_NAME = "Air Piano - step 3: hand landmarks"
ESC_KEY = 27
MAX_FAILURES = 30  # consecutive failed reads before giving up


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Hand landmarks for Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1],
                        help="0 = light model, 1 = full model (default)")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    camera = Camera(args.camera)
    if not camera.is_open():
        show_camera_help(args.camera, "step3_hand_landmarks.py")
        return 1

    tracker = HandTracker(complexity=args.complexity)

    # Counters for the final summary.
    num_frames = 0
    num_with_hand = 0
    num_losses = 0           # transitions from "hand visible" to "hand absent"
    detection_times = []     # in milliseconds
    hand_present_before = False

    num_failures = 0
    smoothed_fps = 0.0
    start = time.perf_counter()
    previous_time = start
    width = height = 0

    print("Show your hand to the camera. Click on the video window, then q or Esc to quit.")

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
            height, width = image.shape[:2]

            # --- Detection (its cost is measured) ---
            before = time.perf_counter()
            detected_hand = tracker.detect(image)
            duration_ms = (time.perf_counter() - before) * 1000.0
            detection_times.append(duration_ms)

            # --- Statistics ---
            if detected_hand is not None:
                num_with_hand += 1
            elif hand_present_before:
                num_losses += 1
            hand_present_before = detected_hand is not None

            now = time.perf_counter()
            frame_duration = now - previous_time
            previous_time = now
            if frame_duration > 0:
                fps = 1.0 / frame_duration
                smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            # --- Display ---
            if detected_hand is not None:
                draw_hand(image, detected_hand)
                write_text(image, "READY", (15, 40), GREEN, 1.0)
            else:
                write_text(image, "HAND ABSENT", (15, 40), RED, 1.0)

            write_text(image, f"{smoothed_fps:4.1f} frames/s   detection {duration_ms:4.1f} ms",
                       (15, height - 45))
            write_text(image, "q or Esc to quit", (15, height - 15))
            cv2.imshow(WINDOW_NAME, image)

            key = cv2.waitKey(1) & 0xFF
            if key in (ord("q"), ord("Q"), ESC_KEY):
                break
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
    print(f"Model                : {'full' if args.complexity == 1 else 'light'} (complexity {args.complexity})")
    print(f"Working image        : {width} x {height}")
    print(f"Frames processed     : {num_frames} in {duration:.1f} s")
    if num_frames > 0 and duration > 0:
        sorted_times = sorted(detection_times)
        median = sorted_times[len(sorted_times) // 2]
        percentile95 = sorted_times[min(len(sorted_times) - 1, int(0.95 * len(sorted_times)))]
        print(f"Average rate         : {num_frames / duration:.1f} frames/s")
        print(f"Detection time       : median {median:.1f} ms, 95 % of frames under {percentile95:.1f} ms")
        print(f"Hand detected        : {num_with_hand} frames out of {num_frames} "
              f"({100.0 * num_with_hand / num_frames:.0f} %)")
        print(f"Hand losses          : {num_losses}")
    return 0 if num_frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
