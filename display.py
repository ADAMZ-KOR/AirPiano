"""Air Piano - drawing functions shared by all scripts.

Reminder: OpenCV stores colours in (blue, green, red) order.

Screen layout of air_piano.py (see draw_interface):
- a dark banner at the top: pinch state, targeted key, help, mode;
- on the left below the banner: the melody (learning mode), then the pinch
  curve and the measurements (when details are shown);
- in the centre: messages (calibration, missing hand);
- at the bottom: the keyboard, with the note just played above it.
Text is drawn on semi-transparent dark backgrounds: it stays readable whatever
the background, and the hand no longer passes "through" the text.
"""

from typing import Optional

import cv2
import numpy as np

from keyboard import NOTES, Keyboard
from hand_tracking import CONNECTIONS, INDEX_TIP, THUMB_TIP, Hand

WHITE = (255, 255, 255)
BLACK = (0, 0, 0)
GREEN = (80, 220, 80)
RED = (60, 60, 235)
YELLOW = (0, 220, 255)
ORANGE = (0, 150, 255)
BLUE = (255, 160, 40)
GREY = (200, 200, 200)

FONT = cv2.FONT_HERSHEY_SIMPLEX

# The keyboard is drawn in a band at the bottom of the image.
KEYBOARD_TOP = 0.72   # fraction of the image height
KEYBOARD_BOTTOM = 0.98

BANNER_HEIGHT = 74   # pixels, information banner at the top of the image
MARGIN = 12          # pixels, left and right text margin


# -------------------------------------------------------------------- text

def write_text(image: np.ndarray, text: str, position: tuple, colour: tuple = WHITE,
               scale: float = 0.7) -> None:
    """Writes text that is readable on any background (black outline).

    OpenCV fonts do not support accents: ASCII text only.
    """
    cv2.putText(image, text, position, FONT, scale, BLACK, 4, cv2.LINE_AA)
    cv2.putText(image, text, position, FONT, scale, colour, 2, cv2.LINE_AA)


def write_text_end(image: np.ndarray, text: str, position: tuple, colour: tuple = GREY,
                   scale: float = 0.45) -> None:
    """Small text without outline, for areas already drawn on a dark background."""
    cv2.putText(image, text, position, FONT, scale, colour, 1, cv2.LINE_AA)


def text_size(text: str, scale: float) -> tuple:
    """Width and height (in pixels) of a text written with write_text()."""
    (width, height), _ = cv2.getTextSize(text, FONT, scale, 2)
    return width, height


def write_text_right(image: np.ndarray, text: str, y: int, colour: tuple = WHITE,
                     scale: float = 0.7) -> None:
    """Like write_text(), but aligned on the right edge of the image."""
    text_width, _ = text_size(text, scale)
    write_text(image, text, (image.shape[1] - text_width - 15, y), colour, scale)


def _point(p) -> tuple:
    return int(round(float(p[0]))), int(round(float(p[1])))


# ------------------------------------------------- backgrounds and labels

def _tint(region: np.ndarray, colour: tuple, opacity: float) -> None:
    """Blends a solid colour into a region of the image (transparency effect)."""
    if region.size == 0:
        return
    layer = np.empty_like(region)
    layer[:] = colour
    cv2.addWeighted(layer, opacity, region, 1.0 - opacity, 0.0, dst=region)


def draw_panel(image: np.ndarray, x0: int, y0: int, x1: int, y1: int,
               opacity: float = 0.55, border: Optional[tuple] = None) -> None:
    """Semi-transparent dark background, clipped to the image edges."""
    height, width = image.shape[:2]
    x0, x1 = max(0, x0), min(width, x1)
    y0, y1 = max(0, y0), min(height, y1)
    if x1 <= x0 or y1 <= y0:
        return
    _tint(image[y0:y1, x0:x1], BLACK, opacity)
    if border is not None:
        cv2.rectangle(image, (x0, y0), (x1 - 1, y1 - 1), border, 1)


def draw_badge(image: np.ndarray, text: str, corner: tuple, colour: tuple,
               scale: float = 0.75, text_colour: Optional[tuple] = None) -> tuple:
    """Solid label (coloured background, contrasting text). corner = top-left (x, y).

    Returns the opposite bottom-right corner (x, y), to place what follows.
    """
    text_width, text_height = text_size(text, scale)
    margin = max(6, int(10 * scale))
    x0, y0 = corner
    x1, y1 = x0 + text_width + 2 * margin, y0 + text_height + 2 * margin
    cv2.rectangle(image, (x0, y0), (x1, y1), colour, -1)
    if text_colour is None:
        text_colour = WHITE if colour == RED else BLACK
    cv2.putText(image, text, (x0 + margin, y1 - margin), FONT, scale, text_colour, 2,
                cv2.LINE_AA)
    return x1, y1


def write_text_centered(image: np.ndarray, text: str, y: int, colour: tuple = WHITE,
                        scale: float = 0.8) -> None:
    """Horizontally centred text on a dark background. y = text baseline."""
    text_width, text_height = text_size(text, scale)
    x = (image.shape[1] - text_width) // 2
    draw_panel(image, x - 14, y - text_height - 12, x + text_width + 14, y + 14, 0.65)
    write_text(image, text, (x, y), colour, scale)


# -------------------------------------------------------------------- hand

def draw_hand(image: np.ndarray, hand: Hand, thumb_and_index: bool = True) -> None:
    """Draws the hand skeleton and, if requested, highlights the thumb and index."""
    points = [_point(p) for p in hand.points]

    for start, end in CONNECTIONS:
        cv2.line(image, points[start], points[end], GREY, 2, cv2.LINE_AA)
    for point in points:
        cv2.circle(image, point, 4, BLUE, -1, cv2.LINE_AA)

    if thumb_and_index:
        cv2.circle(image, points[THUMB_TIP], 9, YELLOW, -1, cv2.LINE_AA)
        cv2.circle(image, points[THUMB_TIP], 9, BLACK, 2, cv2.LINE_AA)
        cv2.circle(image, points[INDEX_TIP], 11, GREEN, -1, cv2.LINE_AA)
        cv2.circle(image, points[INDEX_TIP], 11, BLACK, 2, cv2.LINE_AA)


def draw_pinch_link(image: np.ndarray, hand: Hand, measure: Optional[float],
                    close_threshold: float, open_threshold: float) -> None:
    """Line between the thumb tip and the index tip, coloured by the measure.

    No line     : open hand (above the open threshold).
    Yellow      : between the two thresholds, the pinch is coming.
    Thick green : below the close threshold, the fingers are pinched.
    The visitor thus sees what the machine "looks at" to decide.
    """
    if measure is None:
        return
    thumb, index = _point(hand.points[THUMB_TIP]), _point(hand.points[INDEX_TIP])
    if measure <= close_threshold:
        colour, thickness = GREEN, 5
    elif measure < open_threshold:
        colour, thickness = YELLOW, 3
    else:
        colour, thickness = None, 0
    if colour is not None:
        cv2.line(image, thumb, index, colour, thickness, cv2.LINE_AA)
    cv2.circle(image, thumb, 7, YELLOW, -1, cv2.LINE_AA)
    cv2.circle(image, thumb, 7, BLACK, 2, cv2.LINE_AA)


def draw_cursor(image: np.ndarray, index, index_raw=None) -> None:
    """Draws the index marker and a line down to the keyboard.

    index     : smoothed position (the one used to choose the key).
    index_raw : raw model position, as a small red dot, to show the
                effect of smoothing.
    """
    height = image.shape[0]
    y_keyboard = int(KEYBOARD_TOP * height)
    x, y = _point(index)

    if y < y_keyboard:
        cv2.line(image, (x, y), (x, y_keyboard), GREEN, 2, cv2.LINE_AA)
    cv2.circle(image, (x, y), 11, GREEN, -1, cv2.LINE_AA)
    cv2.circle(image, (x, y), 11, BLACK, 2, cv2.LINE_AA)
    if index_raw is not None:
        cv2.circle(image, _point(index_raw), 3, RED, -1, cv2.LINE_AA)


# ---------------------------------------------------------------- keyboard

def _pixel_bounds(keyboard: Keyboard, number: int, width: int) -> tuple:
    start, end = keyboard.key_bounds(number)
    return (int(round(min(max(start, 0.0), 1.0) * width)),
            int(round(min(max(end, 0.0), 1.0) * width)))


def draw_keyboard(image: np.ndarray, keyboard: Keyboard, selected_key: Optional[int],
                  played_key: Optional[int] = None, dimmed: bool = False,
                  expected_key: Optional[int] = None,
                  error_key: Optional[int] = None) -> None:
    """Draws the seven semi-transparent keys at the bottom of the image.

    selected_key : key under the index (orange, strip at the top).
    played_key   : key whose note was just triggered (green, pressed down).
    error_key    : wrong note in learning mode (red, pressed down).
    expected_key : next note of the melody (blue, yellow frame).
    dimmed       : more discreet keyboard (during calibration).
    """
    height, width = image.shape[:2]
    y0, y1 = int(KEYBOARD_TOP * height), int(KEYBOARD_BOTTOM * height)
    press_depth = max(4, (y1 - y0) // 20)   # a played key "goes down" a few pixels
    expected_frame = None

    for number in range(keyboard.num_keys):
        x0, x1 = _pixel_bounds(keyboard, number, width)
        top = y0
        if number == played_key:
            colour, opacity = GREEN, 0.85
            top = y0 + press_depth
        elif number == error_key:
            colour, opacity = RED, 0.85
            top = y0 + press_depth
        elif number == selected_key:
            colour, opacity = ORANGE, 0.70
        elif number == expected_key:
            colour, opacity = BLUE, 0.55
        else:
            colour, opacity = WHITE, 0.15 if dimmed else 0.45
        if top > y0:
            # Gap left by the pressed key: dark shadow.
            _tint(image[y0:top, x0:x1], BLACK, 0.6)
        _tint(image[top:y1, x0:x1], colour, opacity)
        cv2.rectangle(image, (x0, top), (x1, y1), BLACK, 2)
        if number == selected_key and top == y0 and not dimmed:
            cv2.rectangle(image, (x0 + 2, y0 + 2), (x1 - 2, y0 + 7), WHITE, -1)
        if number == expected_key:
            expected_frame = (x0, x1)

        name = NOTES[number]
        highlighted = number in (played_key, error_key, selected_key)
        scale = 0.95 if highlighted else 0.8
        text_width, _ = text_size(name, scale)
        write_text(image, name, ((x0 + x1 - text_width) // 2, y1 - 15), WHITE, scale)

    # Frame of the expected key, drawn last so it stays visible
    # even when the index is already on it.
    if expected_frame is not None:
        cv2.rectangle(image, (expected_frame[0] + 3, y0 + 3), (expected_frame[1] - 3, y1 - 3),
                      YELLOW, 3)


def draw_played_note(image: np.ndarray, keyboard: Keyboard, key: int, colour: tuple) -> None:
    """Large label with the note name, just above the played key."""
    height, width = image.shape[:2]
    x0, x1 = _pixel_bounds(keyboard, key, width)
    name = NOTES[key]
    scale = 1.3
    text_width, text_height = text_size(name, scale)
    margin = int(10 * scale)
    badge_width = text_width + 2 * margin
    badge_height = text_height + 2 * margin
    x = min(max((x0 + x1 - badge_width) // 2, 0), width - badge_width)
    y = int(KEYBOARD_TOP * height) - badge_height - 10
    draw_badge(image, name, (x, y), colour, scale)


# ------------------------------------------------------- melody and curve

def draw_melody(image: np.ndarray, exercise, now: float, y: int = 115) -> int:
    """Shows the learning-mode melody on a dark background: title, score, notes.

    Notes already played in green, next note framed in yellow, the rest in white.
    y: baseline of the title. Returns the y coordinate of the panel bottom.
    """
    count = len(exercise.notes)
    title = (f"{exercise.number + 1}. {exercise.name}   correct {exercise.correct_count}/{count}   "
             f"errors {exercise.errors}   {exercise.duration(now):.0f} s")
    done = None
    if exercise.finished:
        done = (f"DONE: {exercise.correct_count} correct notes, {exercise.errors} error(s), "
                f"{exercise.duration(now):.1f} s")

    # Panel width: the longest of the lines.
    sizes = [text_size(NOTES[number], 0.7) for number in exercise.notes]
    notes_width = sum(s[0] + 16 for s in sizes) - 16
    width = max(text_size(title, 0.6)[0], notes_width,
                text_size(done, 0.7)[0] if done else 0)
    bottom = y + (82 if done else 50)
    draw_panel(image, MARGIN - 6, y - 24, MARGIN + width + 10, bottom)

    write_text(image, title, (MARGIN, y), scale=0.6)
    x, y_notes = MARGIN, y + 34
    for rank, number in enumerate(exercise.notes):
        name = NOTES[number]
        text_width, text_height = sizes[rank]
        if rank < exercise.position:
            colour = GREEN
        elif rank == exercise.position:
            colour = YELLOW
            cv2.rectangle(image, (x - 5, y_notes - text_height - 7),
                          (x + text_width + 5, y_notes + 8), YELLOW, 2)
        else:
            colour = WHITE
        write_text(image, name, (x, y_notes), colour, 0.7)
        x += text_width + 16

    if done:
        write_text(image, done, (MARGIN, y + 68), GREEN, 0.7)
    return bottom


def draw_curve(image: np.ndarray, values, low_threshold: float, high_threshold: float,
               corner: tuple = (15, 95), size: tuple = (250, 90),
               max_value: float = 1.2) -> None:
    """Plots the recent pinch measure, with the two thresholds.

    values: most recent measures (None when the hand was missing).
    Red line: close threshold. Green line: open threshold.
    """
    x0, y0 = corner
    width, height = size
    _tint(image[y0:y0 + height, x0:x0 + width], BLACK, 0.55)
    cv2.rectangle(image, (x0, y0), (x0 + width, y0 + height), GREY, 1)

    def to_y(value: float) -> int:
        value = min(max(value, 0.0), max_value)
        return int(y0 + height - 1 - value / max_value * (height - 2))

    cv2.line(image, (x0, to_y(low_threshold)), (x0 + width, to_y(low_threshold)), RED, 1)
    cv2.line(image, (x0, to_y(high_threshold)), (x0 + width, to_y(high_threshold)), GREEN, 1)

    values = list(values)
    if len(values) < 2:
        return
    step = width / (len(values) - 1)
    previous = None
    for i, value in enumerate(values):
        if value is None:
            previous = None
            continue
        point = (int(x0 + i * step), to_y(value))
        if previous is not None:
            cv2.line(image, previous, point, WHITE, 2, cv2.LINE_AA)
        previous = point


# ----------------------------------------------- full screen (air_piano)

def draw_interface(image: np.ndarray, *, keyboard: Keyboard, hand: Optional[Hand],
                   index, index_raw, measure: Optional[float],
                   state_text: str, state_colour: tuple,
                   key: Optional[int], green_key: Optional[int],
                   red_key: Optional[int], exercise, now: float,
                   calibrating: bool, calibration_remaining: float, message: str,
                   hand_missing: bool, mode: str, sound_on: bool, combined_decision: bool,
                   details: bool, curve, close_threshold: float, open_threshold: float,
                   fps: float, detection_ms: float) -> None:
    """Draws the whole air_piano.py screen. Drawing only: no decisions here.

    exercise : current exercise in learning mode, otherwise None.
    message  : temporary message to show ("" if none).
    """
    height, width = image.shape[:2]

    # 1. Hand (below everything else) and thumb-index line.
    if hand is not None:
        if details:
            draw_hand(image, hand, thumb_and_index=True)
        draw_pinch_link(image, hand, measure, close_threshold, open_threshold)

    # 2. Keyboard, played note, index cursor.
    draw_keyboard(image, keyboard, None if calibrating else key,
                  played_key=None if calibrating else green_key,
                  dimmed=calibrating,
                  expected_key=exercise.expected_note() if exercise is not None else None,
                  error_key=None if calibrating else red_key)
    if not calibrating:
        if red_key is not None:
            draw_played_note(image, keyboard, red_key, RED)
        elif green_key is not None:
            draw_played_note(image, keyboard, green_key, GREEN)
    if index is not None:
        draw_cursor(image, index, index_raw if details else None)

    # 3. Top banner: state and key (line 1), help and settings (line 2).
    draw_panel(image, 0, 0, width, BANNER_HEIGHT, opacity=0.6)
    draw_badge(image, state_text, (MARGIN, 10), state_colour, 0.75)
    name = NOTES[key] if key is not None and not calibrating else "-"
    write_text_right(image, f"Key: {name}", 40, scale=0.95)
    write_text_end(image, "m mode   1-3 melody   i classifier   c calibrate   r zone   d details   "
                          "q quit", (MARGIN, BANNER_HEIGHT - 12))
    settings = (f"{mode}{'' if sound_on else ' (no sound)'}  |  "
                f"{'thresholds + classifier' if combined_decision else 'thresholds'}")
    (settings_width, _), _ = cv2.getTextSize(settings, FONT, 0.45, 1)
    write_text_end(image, settings, (width - settings_width - 15, BANNER_HEIGHT - 12))

    # 4. Left column: melody, then pinch curve.
    y = BANNER_HEIGHT + 12
    if exercise is not None:
        y = draw_melody(image, exercise, now, y=y + 24) + 10
    if details:
        draw_curve(image, curve, close_threshold, open_threshold,
                   corner=(MARGIN, y), size=(250, 90))
        measure_text = "-" if measure is None else f"{measure:.2f}"
        write_text(image, f"pinch {measure_text}", (MARGIN, y + 112), scale=0.55)
        write_text(image, f"{fps:4.1f} fps   detection {detection_ms:4.1f} ms",
                   (MARGIN, y + 136), GREY, 0.45)
        y += 140

    # 5. Messages in the centre: below the left column, above the keyboard.
    y_message = min(max(int(0.40 * height), y + 45), int(KEYBOARD_TOP * height) - 25)
    if calibrating:
        write_text_centered(image, f"CALIBRATION: sweep from left to right ({calibration_remaining:.0f} s)",
                            y_message, YELLOW, 0.8)
    elif message:
        write_text_centered(image, message, y_message, YELLOW, 0.8)
    elif hand_missing:
        write_text_centered(image, "Show your hand to the camera", y_message, WHITE, 0.9)
