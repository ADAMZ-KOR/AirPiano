"""Air Piano - Step 8a: recording labelled examples.

Goal: build a dataset to train and evaluate a machine-learning decision
layer, and to measure the threshold method on the same gestures.

Labelling requires no manual input: the session TYPE provides the
ground truth.

- "pinches" session (positive examples): every 2 seconds, a signal asks
  for ONE pinch on a randomly drawn key. We therefore know there is
  exactly one deliberate gesture per 2-second slot, without using any
  threshold to know it.
- "traps" session (negative examples): a series of instructions makes
  the user perform gestures that are NOT deliberate pinches (half-closed
  hand, fist, hand seen from the side...). Any note triggered during such
  a session is an unintended trigger.

Each session produces, in the "data" folder:
- a .csv file: one row per frame, with the 21 hand landmarks;
- a .mp4 file: the mirrored video, with nothing drawn on top.
Sessions are independent units: training and evaluation will be done on
different sessions.

Usage (virtual environment activated):
    python collect_data.py pinches
    python collect_data.py traps
    python collect_data.py pinches --count 30 --note "lamp on, 60 cm"

To stop: q or Esc (the session is then marked "interrupted").
"""

import argparse
import csv
import random
import sys
from datetime import datetime
from pathlib import Path

import cv2

from display import GREEN, RED, WHITE, YELLOW, draw_hand, draw_keyboard, write_text, write_text_right
from camera import Camera, show_camera_help
from keyboard import NOTES, Keyboard
from pinch import measure_pinch
from sound import Synth
from hand_tracking import NUM_POINTS, HandTracker

WINDOW_NAME = "Air Piano - data collection"
ESC_KEY = 27
MAX_FAILURES = 30
PREPARATION_TIME = 4.0      # seconds before the first signal
SIGNAL_TIME = 0.7           # how long the word "PINCH" is shown (s)
BASE_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = BASE_DIR / "calibration.json"
DATA_DIR = BASE_DIR / "data"

# Instructions for "traps" sessions: gestures that are not deliberate pinches.
# No accents (OpenCV display).
TRAP_INSTRUCTIONS = [
    "Open hand: move it over all the keys",
    "Relaxed hand, fingers half closed: move it around",
    "Thumb and index very close, WITHOUT touching",
    "Make a fist then open, several times",
    "Turn your hand: palm, side, back",
    "Point the index, thumb folded against the hand",
    "Move your hand out of view and back, several times",
    "Move fast, then touch your face",
]


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Recording examples for Air Piano")
    parser.add_argument("type", choices=["pinches", "traps"], help="session type")
    parser.add_argument("--count", type=int, default=20,
                        help="number of pinches requested (pinches session, default 20)")
    parser.add_argument("--period", type=float, default=2.0,
                        help="seconds between two signals (pinches session, default 2.0)")
    parser.add_argument("--instruction-time", type=float, default=7.0,
                        help="seconds per instruction (traps session, default 7.0)")
    parser.add_argument("--note", type=str, default="",
                        help="free comment on the conditions (lighting, distance, background...)")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--no-video", action="store_true", help="do not record the video")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()

    camera = Camera(args.camera)
    if not camera.is_open():
        show_camera_help(args.camera, "collect_data.py")
        return 1

    tracker = HandTracker()
    keyboard = Keyboard()
    keyboard.load(CALIBRATION_FILE)
    synth = Synth()   # the signal in a "pinches" session is the note to play

    # Session schedule.
    if args.type == "pinches":
        rng = random.Random()   # target keys drawn at random, different in each session
        targets = [rng.randrange(len(NOTES)) for _ in range(args.count)]
        session_duration = PREPARATION_TIME + args.count * args.period
    else:
        targets = []
        session_duration = PREPARATION_TIME + len(TRAP_INSTRUCTIONS) * args.instruction_time

    # Output files.
    DATA_DIR.mkdir(exist_ok=True)
    timestamp = datetime.now().strftime("%Y%m%d_%H%M%S")
    base = DATA_DIR / f"session_{timestamp}_{args.type}"
    csv_path = base.with_suffix(".csv")
    video_path = base.with_suffix(".mp4")
    csv_file = open(csv_path, "w", newline="", encoding="utf-8")
    log = csv.writer(csv_file)
    header = ["t", "frame", "type", "instruction", "slot", "target_key", "hand", "measure"]
    for i in range(NUM_POINTS):
        header += [f"x{i}", f"y{i}", f"z{i}"]
    log.writerow(header)
    video = None   # opened on the first frame, once its size is known

    print(f"Session \"{args.type}\", about {session_duration:.0f} seconds.")
    if args.type == "pinches":
        print("At each signal (the word PINCH and a note played), make ONE pinch on the highlighted key,")
        print("then open your hand again. Do not pinch between two signals.")
    else:
        print("Follow the on-screen instructions. Do NOT make any deliberate thumb-index pinch.")

    num_frames = num_with_hand = 0
    num_failures = 0
    last_signal = -1
    interrupted = False
    start = None   # the session starts at the first frame received

    try:
        while True:
            image = camera.read()
            if image is None:
                num_failures += 1
                if num_failures >= MAX_FAILURES:
                    print("The camera no longer returns frames. Stopping.")
                    interrupted = True
                    break
                continue
            num_failures = 0
            if start is None:
                start = camera.frame_time
            t = camera.frame_time - start
            if t >= session_duration:
                break
            height, width = image.shape[:2]

            # --- Where are we in the schedule? ---
            preparing = t < PREPARATION_TIME
            instruction, slot, target = "prepare", -1, None
            if not preparing:
                if args.type == "pinches":
                    slot = min(int((t - PREPARATION_TIME) / args.period), args.count - 1)
                    target = targets[slot]
                    instruction = "pinch"
                    if slot != last_signal:
                        last_signal = slot
                        synth.play(target)     # sound signal: the note to play
                else:
                    slot = min(int((t - PREPARATION_TIME) / args.instruction_time),
                               len(TRAP_INSTRUCTIONS) - 1)
                    instruction = f"trap{slot + 1}"

            # --- Detection and recording (raw frame, before any drawing) ---
            hand = tracker.detect(image)
            if video is None and not args.no_video:
                video = cv2.VideoWriter(str(video_path), cv2.VideoWriter_fourcc(*"mp4v"), 30.0,
                                        (width, height))
                if not video.isOpened():
                    print("Warning: unable to record the video. The session continues without it.")
                    video = None
                    args.no_video = True
            if video is not None:
                video.write(image)

            row = [f"{t:.4f}", num_frames, args.type, instruction, slot,
                   "" if target is None else target]
            if hand is None:
                row += [0, ""] + [""] * (3 * NUM_POINTS)
            else:
                num_with_hand += 1
                row += [1, f"{measure_pinch(hand):.4f}"]
                for x, y, z in hand.points_norm:
                    row += [f"{x:.5f}", f"{y:.5f}", f"{z:.5f}"]
            log.writerow(row)
            num_frames += 1

            # --- Showing the instructions ---
            # Display arguments are passed by position (thumb-and-index highlight, expected key,
            # colour, scale) so that they do not depend on keyword names.
            if hand is not None:
                draw_hand(image, hand, True)
            draw_keyboard(image, keyboard, None, None, False, target)

            remaining = session_duration - t
            write_text_right(image, f"Session {args.type}", 40, WHITE, 0.8)
            write_text_right(image, f"{remaining:3.0f} s left", 75, WHITE, 0.7)
            if hand is None:
                write_text_right(image, "NO HAND", 105, RED, 0.6)

            if preparing:
                write_text(image, f"Get ready: {PREPARATION_TIME - t:.0f}", (15, 45), YELLOW, 1.1)
                if args.type == "pinches":
                    write_text(image, "At each signal: ONE pinch on the highlighted key",
                               (15, 85), WHITE, 0.65)
                else:
                    write_text(image, "Follow the instructions. NO deliberate pinch.",
                               (15, 85), WHITE, 0.65)
            elif args.type == "pinches":
                since_signal = (t - PREPARATION_TIME) - slot * args.period
                if since_signal < SIGNAL_TIME:
                    write_text(image, f"PINCH: {NOTES[target]}", (15, 50), GREEN, 1.3)
                else:
                    write_text(image, "release and wait", (15, 45), WHITE, 0.9)
                write_text(image, f"pinch {slot + 1} / {args.count}", (15, 85), WHITE, 0.65)
            else:
                since_instruction = (t - PREPARATION_TIME) - slot * args.instruction_time
                write_text(image, TRAP_INSTRUCTIONS[slot], (15, 45), YELLOW, 0.8)
                write_text(image, f"instruction {slot + 1} / {len(TRAP_INSTRUCTIONS)}   "
                                  f"{args.instruction_time - since_instruction:.0f} s left   "
                                  f"(no deliberate pinch)", (15, 85), WHITE, 0.6)

            cv2.imshow(WINDOW_NAME, image)
            code = cv2.waitKey(1) & 0xFF
            if code in (ord("q"), ord("Q"), ESC_KEY):
                interrupted = True
                break
    except KeyboardInterrupt:
        interrupted = True
    finally:
        synth.close()
        tracker.close()
        camera.close()
        cv2.destroyAllWindows()
        csv_file.close()
        if video is not None:
            video.release()

    # An interrupted session is kept, but its name says so, to exclude it from the analysis.
    if interrupted:
        for path in (csv_path, video_path):
            if path.exists():
                path.rename(path.with_name(path.stem + "_interrupted" + path.suffix))
        csv_path = csv_path.with_name(csv_path.stem + "_interrupted.csv")

    # Session record: recording conditions, for the report.
    with open(DATA_DIR / "sessions.txt", "a", encoding="utf-8") as record:
        record.write(f"{csv_path.name} | type {args.type} | {num_frames} frames | "
                     f"hand {num_with_hand} | {'INTERRUPTED' if interrupted else 'complete'} | "
                     f"{args.note}\n")

    print()
    print("=== Summary ===")
    print(f"Session               : {args.type}" + (" (INTERRUPTED)" if interrupted else ""))
    print(f"Frames recorded       : {num_frames}")
    if num_frames > 0:
        print(f"Hand detected         : {num_with_hand} frames out of {num_frames} "
              f"({100.0 * num_with_hand / num_frames:.0f} %)")
    print(f"Data                  : {csv_path}")
    if not args.no_video:
        print(f"Video                 : {csv_path.with_suffix('.mp4')}")
    return 0 if num_frames > 0 and not interrupted else 1


if __name__ == "__main__":
    sys.exit(main())
