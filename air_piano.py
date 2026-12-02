"""Air Piano - main application (free and learning modes).

The index finger chooses a key, a thumb-index pinch plays the note.

- Free mode: play whatever you like.
- Learning mode: a melody is shown, the next note is highlighted, and each
  note played is compared with the expected note.

Two ways to decide that a pinch is a note:
- "thresholds": the state machine on the thumb-index distance (default);
- "combined": the thresholds propose, a classifier trained on examples
  (train.py) looks at the hand shape and can refuse.

Usage (virtual environment activated):
    python air_piano.py
    python air_piano.py --close-threshold 0.22 --open-threshold 0.30   # try other thresholds
    python air_piano.py --delay 0.15                                   # other selection delay
    python air_piano.py --decision combined                            # thresholds + classifier approval
    python air_piano.py --direct-read                                  # old camera reading (fallback)
    python air_piano.py --camera 1

Computer keyboard shortcuts (video window in front):
    m : switch mode (free / learning)
    i : turn the classifier on or off ("thresholds" or "combined" decision)
    1, 2, 3 : choose a melody and (re)start the exercise
    c : calibrate (sweep the hand from left to right for 5 seconds)
    r : go back to the default zone
    d : show or hide the skeleton, the raw point and the curve
    q or Esc : quit

Each run saves a log in the "logs" folder (one row per frame), used for
tuning and evaluation.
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

from display import GREEN, RED, YELLOW, draw_interface
from learning import CORRECT, MELODIES, WRONG, Exercise
from camera import Camera, show_camera_help
from features import FeatureExtractor
from classifier import PinchClassifier
from keyboard import NOTES, Keyboard
from smoothing import PointFilter
from pinch import (STATE_ABSENT, STATE_PINCHED, STATE_READY, STATE_WAITING,
                   DEFAULT_CLOSE_THRESHOLD, DEFAULT_OPEN_THRESHOLD, PinchDetector,
                   SelectionMemory, measure_pinch)
from sound import Synth
from hand_tracking import INDEX_TIP, HandTracker

WINDOW_NAME = "Air Piano"
ESC_KEY = 27
MAX_FAILURES = 30              # consecutive failed reads before giving up
MAX_SKIPPED_DISPLAYS = 1       # never skip two displays in a row
CALIBRATION_DURATION = 5.0     # seconds
MESSAGE_DURATION = 3.0         # seconds a message stays on screen
FLASH_DURATION = 0.30          # minimum time the played key stays highlighted (s)
MODE_FREE = "free"
MODE_LEARNING = "learning"
# The key selected 0.1 s before the pinch is played. Value chosen by replaying a real
# session: with 0.2 s, pinching right on arrival on a key played the previous one.
DEFAULT_SELECTION_DELAY = 0.10
CURVE_POINTS = 60              # length of the displayed curve (in frames)
BASE_DIR = Path(__file__).resolve().parent
CALIBRATION_FILE = BASE_DIR / "calibration.json"
MODEL_FILE = BASE_DIR / "pinch_model.json"
LOGS_DIR = BASE_DIR / "logs"

STATE_TEXTS = {
    STATE_ABSENT: ("NO HAND", RED),
    STATE_WAITING: ("OPEN YOUR HAND", YELLOW),
    STATE_READY: ("READY", GREEN),
    STATE_PINCHED: ("PINCH DETECTED", YELLOW),
}


def parse_arguments() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Air Piano: a virtual piano controlled by gestures")
    parser.add_argument("--camera", type=int, default=0, help="camera number (default 0)")
    parser.add_argument("--complexity", type=int, default=1, choices=[0, 1],
                        help="0 = light model, 1 = full model (default)")
    parser.add_argument("--close-threshold", type=float, default=DEFAULT_CLOSE_THRESHOLD,
                        help=f"close threshold (default {DEFAULT_CLOSE_THRESHOLD})")
    parser.add_argument("--open-threshold", type=float, default=DEFAULT_OPEN_THRESHOLD,
                        help=f"open threshold (default {DEFAULT_OPEN_THRESHOLD})")
    parser.add_argument("--closing-frames", type=int, default=1,
                        help="consecutive frames required to accept a pinch (default 1)")
    parser.add_argument("--delay", type=float, default=DEFAULT_SELECTION_DELAY,
                        help=f"selection delay in seconds (default {DEFAULT_SELECTION_DELAY})")
    parser.add_argument("--fps", type=int, default=None,
                        help="frame rate requested from the camera, e.g. 30 (experimental, may be ignored)")
    parser.add_argument("--direct-read", action="store_true",
                        help="read the camera without a separate thread (fallback)")
    parser.add_argument("--decision", choices=["thresholds", "combined"], default="thresholds",
                        help="thresholds only (default) or thresholds + classifier approval")
    parser.add_argument("--ai-threshold", type=float, default=None,
                        help="minimum probability for the classifier to accept (default: "
                             "the model's own)")
    parser.add_argument("--volume", type=float, default=0.5, help="volume from 0 to 1 (default 0.5)")
    parser.add_argument("--no-log", action="store_true", help="do not save a log")
    return parser.parse_args()


def main() -> int:
    args = parse_arguments()
    if not args.close_threshold < args.open_threshold:
        print("The close threshold must be lower than the open threshold.")
        return 1

    camera = Camera(args.camera, fps=args.fps, threaded=not args.direct_read)
    if not camera.is_open():
        show_camera_help(args.camera, "air_piano.py")
        return 1

    tracker = HandTracker(args.complexity)
    point_filter = PointFilter()
    keyboard = Keyboard()
    keyboard.load(CALIBRATION_FILE)
    detector = PinchDetector(args.close_threshold, args.open_threshold,
                             closing_frames=args.closing_frames)
    memory = SelectionMemory()

    # Learned decision layer (optional).
    extractor = FeatureExtractor()
    classifier = PinchClassifier.load(MODEL_FILE)
    if classifier is not None and args.ai_threshold is not None:
        classifier.threshold = args.ai_threshold
    combined_decision = args.decision == "combined"
    if combined_decision and classifier is None:
        print("No usable model (pinch_model.json): run train.py first. "
              "Using thresholds only.")
        combined_decision = False
    ai_refusal_count = 0
    pinch_refused = False          # was the current pinch refused by the classifier?

    synth = Synth(volume=min(max(args.volume, 0.0), 1.0))  # the notes are prepared here

    # Log: one row per frame.
    log_file = log = None
    log_path = None
    if not args.no_log:
        LOGS_DIR.mkdir(exist_ok=True)
        log_path = LOGS_DIR / f"air_piano_{datetime.now():%Y%m%d_%H%M%S}.csv"
        log_file = open(log_path, "w", newline="", encoding="utf-8")
        log = csv.writer(log_file)
        log.writerow(["t", "hand", "measure", "state", "key", "x_raw", "x_smooth", "y_smooth",
                      "trigger", "key_played", "internal_delay_ms",
                      "camera_wait_ms", "processing_ms", "frame_age_ms",
                      "detection_ms", "drawing_ms", "display_ms",
                      "mode", "melody", "expected", "result",
                      "decision", "p_ai", "ai_refusal"])

    show_details = True
    calibration_end = None
    calibration_positions = []
    message, message_end = "", 0.0
    played_key = None              # last triggered key
    flash_end = 0.0
    mode = MODE_FREE
    exercise = None                # current exercise (learning mode)
    last_note_wrong = False        # was the last note played a mistake?
    finished_exercises = []        # summaries of finished exercises
    curve = deque(maxlen=CURVE_POINTS)

    # Counters for the final summary.
    frame_count = frames_with_hand = display_count = 0
    skipped_displays = 0
    estimated_display_time = 0.025    # seconds; continuously corrected by measurement
    measures = []                  # all measures (hand present)
    played_notes = []              # names of the triggered notes
    internal_delays = []           # ms between frame arrival and the play command
    camera_waits = []              # ms spent waiting for the next frame
    processing_times = []          # ms of work per frame (detection, drawing, display)
    frame_ages = []                # ms between frame arrival and the start of its processing
    detection_times, drawing_times, display_times = [], [], []

    failures = 0
    smoothed_fps = 0.0
    start = time.perf_counter()
    previous_time = start
    width = height = 0

    print("Point at a key with your index finger, then pinch thumb and index to play it.")
    print("m: mode, 1-3: melody, i: classifier, c: calibrate, r: default zone, "
          "d: details, q: quit.")

    try:
        while True:
            before_read = time.perf_counter()
            image = camera.read()
            if image is None:
                failures += 1
                if failures >= MAX_FAILURES:
                    print("The camera no longer returns frames. Stopping.")
                    break
                continue
            failures = 0
            frame_count += 1
            processing_start = time.perf_counter()
            # Reference time: the frame's arrival, not the start of its processing.
            now = camera.frame_time
            camera_wait = (processing_start - before_read) * 1000.0
            frame_age = (processing_start - now) * 1000.0
            height, width = image.shape[:2]
            calibrating = calibration_end is not None

            # --- 1. Hand detection ---
            hand = tracker.detect(image)
            detection_end = time.perf_counter()
            detection_ms = (detection_end - processing_start) * 1000.0

            # --- 2. Pinch measure and decision ---
            if hand is None:
                measure = None
                point_filter.reset()
                memory.clear()
                extractor.reset()
                features = None
                index_raw = index = None
            else:
                frames_with_hand += 1
                measure = measure_pinch(hand)
                measures.append(measure)
                # Computed on every frame: they need the recent history.
                features = extractor.compute(hand.points_norm, now)
                index_raw = hand.points[INDEX_TIP]
                index = point_filter.filter(index_raw, now)
            curve.append(measure)

            # Nothing is played during calibration.
            trigger = detector.update(measure, now) and not calibrating

            # Combined decision: the thresholds propose, the classifier can refuse.
            # Timing is still handled by the state machine: a refused pinch must
            # still be released before another one can be played.
            p_ai = None
            ai_refusal = False
            if detector.state != STATE_PINCHED:
                pinch_refused = False
            if trigger and classifier is not None and features is not None:
                p_ai = classifier.probability(features)
                if combined_decision and p_ai <= classifier.threshold:
                    ai_refusal = pinch_refused = True
                    trigger = False
                    ai_refusal_count += 1
                    print(f"  refused by classifier (t = {now - start:6.2f} s, "
                          f"measure = {measure:.2f}, probability = {p_ai:.2f})")

            # --- 3. Key selection ---
            # During a pinch the selection is frozen: the index moves because of
            # the gesture itself, not because the user is changing key.
            if index is None:
                key = keyboard.update(None)
            elif detector.state == STATE_PINCHED:
                key = keyboard.key
            else:
                key = keyboard.update(float(index[0]) / width)
                memory.add(now, key)

            # --- 4. Note: choosing the key and playing the sound ---
            internal_delay = None
            note_triggered = False
            # Expected note BEFORE the played note advances the melody (for the log).
            in_exercise = mode == MODE_LEARNING and exercise is not None
            expected = exercise.expected_note() if in_exercise else None
            result = ""
            if trigger:
                # Key targeted just before the gesture; failing that, the current key.
                played_key = memory.key_at(now - args.delay)
                if played_key is None:
                    played_key = key
                if played_key is not None:
                    synth.play(played_key)   # returns immediately
                    internal_delay = (time.perf_counter() - now) * 1000.0
                    internal_delays.append(internal_delay)
                    note_triggered = True
                    flash_end = now + FLASH_DURATION
                    played_notes.append(NOTES[played_key])

                    # Learning mode: comparison with the expected note.
                    last_note_wrong = False
                    if in_exercise and not exercise.finished:
                        result = exercise.play(played_key, now)
                        last_note_wrong = result == WRONG
                    comment = ""
                    if result == CORRECT:
                        comment = "  correct note"
                    elif result == WRONG:
                        comment = f"  WRONG, expected {NOTES[expected]}"
                    print(f"  note {len(played_notes):3d}: {NOTES[played_key]:<3} "
                          f"(t = {now - start:6.2f} s, measure = {measure:.2f}){comment}")
                    if result == CORRECT and exercise.finished:
                        finished_exercises.append(exercise.summary(now))
                        print(f"  >> Finished - {finished_exercises[-1]}")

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

            # --- 6. Frame rate ---
            frame_time = now - previous_time
            previous_time = now
            if frame_time > 0:
                fps = 1.0 / frame_time
                smoothed_fps = fps if smoothed_fps == 0 else 0.9 * smoothed_fps + 0.1 * fps

            # --- 7. Display ---
            # The note has already gone out: display comes after. If there is not
            # enough time left to redraw before the next frame arrives, this
            # drawing is skipped (never twice in a row). This way detection sees
            # every camera frame without making them wait.
            do_display = (skipped_displays >= MAX_SKIPPED_DISPLAYS
                          or estimated_display_time < camera.time_to_next_frame())
            code = 255          # "no key"
            drawing = display = 0.0
            if do_display:
                skipped_displays = 0
                display_count += 1
                drawing_start = time.perf_counter()
                green_key = red_key = None
                if played_key is not None and (detector.state == STATE_PINCHED or now < flash_end):
                    if last_note_wrong:
                        red_key = played_key
                    else:
                        green_key = played_key
                in_exercise = mode == MODE_LEARNING and exercise is not None

                state_text, state_colour = STATE_TEXTS[detector.state]
                if pinch_refused and detector.state == STATE_PINCHED:
                    state_text, state_colour = "REFUSED BY CLASSIFIER", RED

                # All drawing lives in display.py: here we only pass the state on.
                draw_interface(
                    image, keyboard=keyboard, hand=hand, index=index, index_raw=index_raw,
                    measure=measure, state_text=state_text, state_colour=state_colour,
                    key=key, green_key=green_key, red_key=red_key,
                    exercise=exercise if in_exercise else None, now=now,
                    calibrating=calibrating,
                    calibration_remaining=max(0.0, calibration_end - now) if calibrating else 0.0,
                    message=message if now < message_end else "",
                    hand_missing=hand is None, mode=mode, sound_on=synth.active,
                    combined_decision=combined_decision, details=show_details, curve=curve,
                    close_threshold=detector.close_threshold,
                    open_threshold=detector.open_threshold,
                    fps=smoothed_fps, detection_ms=detection_ms)
                drawing_end = time.perf_counter()
                cv2.imshow(WINDOW_NAME, image)
                code = cv2.waitKey(1) & 0xFF
                display_end = time.perf_counter()
                drawing = (drawing_end - drawing_start) * 1000.0
                display = (display_end - drawing_end) * 1000.0
                drawing_times.append(drawing)
                display_times.append(display)
                estimated_display_time = (0.9 * estimated_display_time
                                          + 0.1 * (display_end - drawing_start))
            else:
                skipped_displays += 1

            processing = (time.perf_counter() - processing_start) * 1000.0
            camera_waits.append(camera_wait)
            processing_times.append(processing)
            frame_ages.append(frame_age)
            detection_times.append(detection_ms)

            # --- 8. Log (one row per frame) ---
            if log is not None:
                log.writerow([
                    f"{now - start:.4f}",
                    0 if hand is None else 1,
                    "" if measure is None else f"{measure:.4f}",
                    detector.state,
                    "" if key is None else key,
                    "" if index_raw is None else f"{float(index_raw[0]):.1f}",
                    "" if index is None else f"{float(index[0]):.1f}",
                    "" if index is None else f"{float(index[1]):.1f}",
                    1 if note_triggered else 0,
                    played_key if note_triggered else "",
                    "" if internal_delay is None else f"{internal_delay:.1f}",
                    f"{camera_wait:.1f}",
                    f"{processing:.1f}",
                    f"{frame_age:.1f}",
                    f"{detection_ms:.1f}",
                    f"{drawing:.1f}" if do_display else "",
                    f"{display:.1f}" if do_display else "",
                    mode,
                    exercise.number + 1 if exercise is not None and mode == MODE_LEARNING else "",
                    "" if expected is None else expected,
                    result,
                    "combined" if combined_decision else "thresholds",
                    "" if p_ai is None else f"{p_ai:.3f}",
                    1 if ai_refusal else 0,
                ])

            # --- 9. Computer keyboard ---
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
            elif code in (ord("i"), ord("I")):
                if classifier is None:
                    message = "No model: run train.py"
                else:
                    combined_decision = not combined_decision
                    message = "Classifier on" if combined_decision else "Classifier off"
                message_end = time.perf_counter() + MESSAGE_DURATION
            elif code in (ord("m"), ord("M")):
                if mode == MODE_FREE:
                    mode = MODE_LEARNING
                    if exercise is None:
                        exercise = Exercise(0)
                else:
                    mode = MODE_FREE
                last_note_wrong = False
            elif code in (ord("1"), ord("2"), ord("3")):
                melody_number = code - ord("1")
                if melody_number < len(MELODIES):
                    mode = MODE_LEARNING
                    exercise = Exercise(melody_number)   # (re)starts the chosen melody
                    last_note_wrong = False
            if (do_display and display_count > 5
                    and cv2.getWindowProperty(WINDOW_NAME, cv2.WND_PROP_VISIBLE) < 1):
                break
    except KeyboardInterrupt:
        pass  # Ctrl+C in the Terminal: exit cleanly.
    finally:
        audio_latency = synth.latency_ms
        synth.close()
        tracker.close()
        camera.close()
        cv2.destroyAllWindows()
        if log_file is not None:
            log_file.close()

    duration = time.perf_counter() - start
    print()
    print("=== Summary ===")
    print(f"Thresholds            : close {detector.close_threshold:.2f}, "
          f"open {detector.open_threshold:.2f} "
          f"(confirmed after {detector.open_duration * 1000:.0f} ms, or immediately above "
          f"{detector.clear_open_threshold:.2f})")
    print(f"Selection delay       : {args.delay:.2f} s")
    print(f"Keyboard zone         : from {keyboard.left:.2f} to {keyboard.right:.2f} of the width")
    print(f"Frames processed      : {frame_count} in {duration:.1f} s")
    if frame_count > 0 and duration > 0:
        print(f"Average frame rate    : {frame_count / duration:.1f} frames/s")
        print(f"Hand detected         : {frames_with_hand} frames out of {frame_count} "
              f"({100.0 * frames_with_hand / frame_count:.0f} %)")
    print(f"Decision at end of session: {'thresholds + classifier' if combined_decision else 'thresholds only'}")
    print(f"Notes triggered       : {len(played_notes)}")
    if classifier is not None:
        print(f"Classifier refusals   : {ai_refusal_count} (probability threshold {classifier.threshold:.2f})")
    if played_notes:
        print(f"Sequence played       : {' '.join(played_notes)}")
    if finished_exercises:
        print("Exercises finished    :")
        for summary in finished_exercises:
            print(f"  - {summary}")
    if measures:
        c5, c50, c95 = np.percentile(measures, [5, 50, 95])
        print(f"Pinch measure         : percentiles 5/50/95 = {c5:.2f} / {c50:.2f} / {c95:.2f}")
    if internal_delays:
        print(f"Frame -> play command delay: median {np.median(internal_delays):.1f} ms, "
              f"maximum {max(internal_delays):.1f} ms")
    if processing_times:
        print(f"Camera reading        : {'separate thread' if camera.threaded else 'direct'}")
        print(f"Camera wait           : median {np.median(camera_waits):.1f} ms per frame")
        print(f"Frame age at start of processing: median {np.median(frame_ages):.1f} ms")
        print(f"Processing per frame  : median {np.median(processing_times):.1f} ms")
        print(f"  detection           : median {np.median(detection_times):.1f} ms")
        if drawing_times:
            print(f"  drawing             : median {np.median(drawing_times):.1f} ms (displayed frames)")
            print(f"  on-screen display   : median {np.median(display_times):.1f} ms (displayed frames)")
        print(f"Frames displayed      : {display_count} out of {frame_count}")
    if audio_latency is not None:
        print(f"Audio latency reported by the system: {audio_latency:.0f} ms")
    if log_path is not None:
        print(f"Log saved             : {log_path}")
    return 0 if frame_count > 0 else 1


if __name__ == "__main__":
    sys.exit(main())
