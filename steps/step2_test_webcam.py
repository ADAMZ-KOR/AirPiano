"""Air Piano - Step 2: webcam test.

Goal: check that the built-in webcam opens, show its mirrored image
and measure the actual frame rate (frames per second).

Run (virtual environment activated):
    python steps/step2_test_webcam.py
    python steps/step2_test_webcam.py --camera 1     # if camera 0 is not the right one

To quit: q or Esc key (the video window must be in front).
"""

import argparse
import sys
import time

import cv2

WINDOW_NAME = "Air Piano - webcam test"
ESC_KEY = 27
MAX_FAILURES = 30  # consecutive failed reads before giving up


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Webcam test for Air Piano")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--width", type=int, default=1280, help="requested width in pixels")
    parser.add_argument("--height", type=int, default=720, help="requested height in pixels")
    return parser.parse_args()


def open_camera(number: int, width: int, height: int) -> cv2.VideoCapture:
    # On macOS, AVFoundation is the native camera access system.
    if sys.platform == "darwin":
        camera = cv2.VideoCapture(number, cv2.CAP_AVFOUNDATION)
    else:
        camera = cv2.VideoCapture(number)

    # These are requests: the camera picks the closest resolution it can
    # deliver. The actual resolution is read back from the frames.
    camera.set(cv2.CAP_PROP_FRAME_WIDTH, width)
    camera.set(cv2.CAP_PROP_FRAME_HEIGHT, height)
    return camera


def write_text(image, text: str, line: int) -> None:
    """Writes a line of text that is readable on any background.

    OpenCV fonts do not support accents: text must be ASCII.
    """
    position = (15, 35 + 32 * line)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
    cv2.putText(image, text, position, cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)


def main() -> int:
    args = parse_arguments()
    camera = open_camera(args.camera, args.width, args.height)

    if not camera.isOpened():
        print(f"Cannot open camera {args.camera}.")
        print("- Allow the Terminal: System Settings > Privacy & Security > Camera,")
        print("  then quit the Terminal completely (Cmd+Q) and restart it.")
        print("- Close the applications using the webcam (FaceTime, Zoom, Teams...).")
        print("- Try another number: python steps/step2_test_webcam.py --camera 1")
        return 1

    num_frames = 0
    num_failures = 0
    smoothed_fps = 0.0
    start = time.perf_counter()
    previous_time = start
    actual_width = actual_height = 0

    print("Webcam open. Click on the video window, then press q or Esc to quit.")

    try:
        while True:
            ok, image = camera.read()
            if not ok:
                num_failures += 1
                if num_failures >= MAX_FAILURES:
                    print("The camera no longer returns frames. Stopping.")
                    break
                continue
            num_failures = 0
            num_frames += 1

            # Mirror effect: horizontal flip, so that a hand moving to the
            # right also moves to the right on screen.
            image = cv2.flip(image, 1)
            actual_height, actual_width = image.shape[:2]

            # Instantaneous frame rate, smoothed so the display does not jump.
            now = time.perf_counter()
            frame_duration = now - previous_time
            previous_time = now
            if frame_duration > 0:
                fps = 1.0 / frame_duration
                smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            write_text(image, f"{actual_width} x {actual_height}  -  {smoothed_fps:4.1f} frames/s", 0)
            write_text(image, "Mirrored image  -  q or Esc to quit", 1)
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
        camera.release()
        cv2.destroyAllWindows()

    duration = time.perf_counter() - start
    print()
    print("=== Summary ===")
    print(f"Camera            : {args.camera}")
    print(f"Actual resolution : {actual_width} x {actual_height}")
    print(f"Frames displayed  : {num_frames} in {duration:.1f} s")
    if duration > 0 and num_frames > 0:
        print(f"Average rate      : {num_frames / duration:.1f} frames/s")
    return 0 if num_frames > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
