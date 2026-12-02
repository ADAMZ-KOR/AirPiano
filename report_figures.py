"""Air Piano - Step 9c: report figures, produced from the recordings.

This script produces the images and numbers illustrated in the report:

1. fig_steps.png       : the steps of the classical pipeline on ONE frame
                         (frame, Cr, thresholding, morphology, reference,
                         subtraction, region + contour, MediaPipe landmarks).
2. fig_conditions.png  : one frame per condition (close, normal, far, dark)
                         with the classical region (green) and MediaPipe's
                         box (blue).
3. cr_histogram.csv    : distribution of Cr in the palm and in the background,
                         for the "lamp, normal distance" recording.

Frame selection: to avoid picking a flattering example "by hand", each
selected frame is the one whose overlap (IoU) is closest to the median of
its recording. When the classical pipeline finds no region, the frame's
overlap is 0.

No extra dependency: OpenCV and NumPy only.

Usage (virtual environment activated):
    python report_figures.py
Results in the "results/figures" folder.
"""

import csv
import sys
from pathlib import Path

import cv2
import numpy as np

import classical_segmentation as sc
from features import load_session
from hand_tracking import CONNECTIONS

FIGURES_DIR = sc.RESULTS_DIR / "figures"

# Order and labels of the conditions (notes entered during data collection).
CONDITIONS = [
    ("lamp, close", "Lamp, close"),
    ("lamp, normal", "Lamp, normal distance"),
    ("lamp, far", "Lamp, far"),
    ("dark, normal", "Dark"),
]
STEPS_CONDITION = "lamp, normal"        # recording used for the steps figure and the histogram

GREEN = (60, 200, 60)                   # classical region (BGR)
BLUE = (255, 120, 0)                    # MediaPipe box (BGR)
PALM_POINTS = [0, 1, 5, 9, 13, 17]      # MediaPipe landmarks that outline the palm


# ---------------------------------------------------------- frame selection

def pinch_sessions() -> dict:
    """Maps each condition to its readable pinches recording."""
    conditions = sc.read_conditions()
    found = {}
    for path in sorted(sc.DATA_DIR.glob("session_*_pinches.csv")):
        condition = conditions.get(path.name, "")
        if condition and condition not in found and path.with_suffix(".mp4").exists():
            found[condition] = path
    return found


def overlaps(csv_path: Path):
    """IoU of each frame where MediaPipe sees the hand (0 if there is no classical region)."""
    session = load_session(csv_path)
    reference = sc.static_skin_reference(csv_path.with_suffix(".mp4"))
    video = cv2.VideoCapture(str(csv_path.with_suffix(".mp4")))
    ious = {}
    index = 0
    while True:
        ok, image = video.read()
        if not ok or index >= len(session["t"]):
            break
        if session["hand"][index]:
            height, width = image.shape[:2]
            result = sc.segment_hand(image, reference)["result"]
            box_ai = sc.mediapipe_box(session["points"][index], width, height)
            ious[index] = sc.iou(result[2], box_ai) if result is not None else 0.0
        index += 1
    video.release()
    return session, reference, ious


def median_frame(ious: dict) -> int:
    """Index of the frame whose IoU is closest to the median."""
    indices = np.array(sorted(ious))
    values = np.array([ious[n] for n in indices])
    return int(indices[np.argmin(np.abs(values - np.median(values)))])


def read_frame(csv_path: Path, index: int) -> np.ndarray:
    video = cv2.VideoCapture(str(csv_path.with_suffix(".mp4")))
    video.set(cv2.CAP_PROP_POS_FRAMES, index)
    ok, image = video.read()
    video.release()
    if not ok:
        raise RuntimeError(f"Frame {index} unreadable in {csv_path.with_suffix('.mp4').name}")
    return image


# ------------------------------------------------------------------ drawing

def to_colour(image: np.ndarray) -> np.ndarray:
    return cv2.cvtColor(image, cv2.COLOR_GRAY2BGR) if image.ndim == 2 else image


def compared_image(image, session, reference, index, thickness=3, gain=1.0):
    """Augmented image: classical region and its box (green), MediaPipe box (blue)."""
    height, width = image.shape[:2]
    steps = sc.segment_hand(image, reference)
    result = steps["result"]
    background = cv2.convertScaleAbs(image, alpha=gain) if gain != 1.0 else image    # brightened for display only
    if result is not None:
        output = sc.augmented_image(background, result[0], sc.prewitt_contour(result[0]), "")
        x0, y0, x1, y1 = [int(v) for v in result[2]]
        cv2.rectangle(output, (x0, y0), (x1, y1), GREEN, thickness)
    else:
        output = background.copy()
    x0, y0, x1, y1 = [int(v) for v in sc.mediapipe_box(session["points"][index], width, height)]
    cv2.rectangle(output, (x0, y0), (x1, y1), BLUE, thickness)
    return output, steps


def landmarks_image(image, session, index):
    """Skeleton of the 21 MediaPipe landmarks recorded for this frame."""
    height, width = image.shape[:2]
    output = image.copy()
    points = (session["points"][index][:, :2] * [width, height]).astype(int)
    for a, b in CONNECTIONS:
        cv2.line(output, tuple(int(v) for v in points[a]), tuple(int(v) for v in points[b]), (255, 255, 255), 3, cv2.LINE_AA)
    for point in points:
        cv2.circle(output, tuple(int(v) for v in point), 6, (255, 150, 40), -1, cv2.LINE_AA)
    return output


def contact_sheet(panels, columns, size, margin=14, banner=40, scale=0.62):
    """Arranges panels (image, title) in a grid, on a white background, title above each panel."""
    width, height = size
    rows = (len(panels) + columns - 1) // columns
    output = np.full((rows * (height + banner) + margin, columns * (width + margin) + margin, 3), 255, np.uint8)
    for i, (image, title) in enumerate(panels):
        x = margin + (i % columns) * (width + margin)
        y = (i // columns) * (height + banner) + banner
        output[y:y + height, x:x + width] = cv2.resize(to_colour(image), (width, height), interpolation=cv2.INTER_AREA)
        cv2.putText(output, title, (x, y - 12), cv2.FONT_HERSHEY_SIMPLEX, scale, (30, 30, 30), 1, cv2.LINE_AA)
    return output


# ---------------------------------------------------------------- histogram

def cr_samples(csv_path: Path, step: int = 15):
    """Cr values in the palm and in the background, one frame out of "step".

    Palm      : convex hull of the palm landmarks, slightly eroded.
    Background: one pixel out of 50, outside the hand box enlarged by 40 pixels.
    """
    session = load_session(csv_path)
    video = cv2.VideoCapture(str(csv_path.with_suffix(".mp4")))
    palm, background = [], []
    index = 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        if index % step == 0 and index < len(session["t"]) and session["hand"][index]:
            _, _, cr = sc.ycbcr_components(image)
            height, width = cr.shape
            points = (session["points"][index][PALM_POINTS, :2] * [width, height]).astype(np.int32)
            mask = np.zeros((height, width), np.uint8)
            cv2.fillConvexPoly(mask, cv2.convexHull(points), 255)
            mask = cv2.erode(mask, np.ones((5, 5), np.uint8))
            x0, y0, x1, y1 = [int(v) for v in sc.mediapipe_box(session["points"][index], width, height)]
            outside_hand = np.ones((height, width), bool)
            outside_hand[max(0, y0 - 40):y1 + 40, max(0, x0 - 40):x1 + 40] = False
            palm.append(cr[mask > 0])
            background.append(cr.ravel()[np.flatnonzero(outside_hand.ravel())[::50]])
        index += 1
    video.release()
    return np.concatenate(palm), np.concatenate(background)


# --------------------------------------------------------------------- main

def main() -> int:
    sessions = pinch_sessions()
    missing = [name for name, _ in CONDITIONS if name not in sessions]
    if missing:
        print("Pinch recordings not found for:", ", ".join(missing))
        print("Check the \"data\" folder and the sessions.txt file.")
        return 1
    FIGURES_DIR.mkdir(parents=True, exist_ok=True)

    print("Frame selection (frame whose IoU is closest to the median of the recording)")
    choice = {}
    for name, _ in CONDITIONS:
        session, reference, ious = overlaps(sessions[name])
        index = median_frame(ious)
        no_region = sum(1 for v in ious.values() if v == 0.0)
        choice[name] = (session, reference, index, ious[index])
        print(f"  {name:14s} {sessions[name].name} : frame {index}, IoU {ious[index]:.2f} "
              f"(median over {len(ious)} frames with hand: {np.median(list(ious.values())):.2f}; "
              f"IoU zero on {100 * no_region / len(ious):.0f} % of them)")

    # 1. The pipeline steps on one frame
    session, reference, index, iou = choice[STEPS_CONDITION]
    image = read_frame(sessions[STEPS_CONDITION], index)
    compared, steps = compared_image(image, session, reference, index)
    _, _, cr = sc.ycbcr_components(image)
    panels = [
        (image, "(a) Mirrored frame"),
        (cr, "(b) Cr component"),
        (steps["skin"], f"(c) Threshold Cr >= {sc.CR_THRESHOLD}"),
        (steps["filtered_skin"], "(d) Opening and closing"),
        (reference, "(e) Static-skin reference"),
        (steps["moving"], "(f) After subtraction"),
        (compared, "(g) Region, contour and boxes"),
        (landmarks_image(image, session, index), "(h) Model landmarks, same frame"),
    ]
    cv2.imwrite(str(FIGURES_DIR / "fig_steps.png"), contact_sheet(panels, 4, (480, 270)))
    print(f"\nfig_steps.png      : frame {index} of {sessions[STEPS_CONDITION].name} (IoU {iou:.2f})")

    # 2. One frame per condition
    panels = []
    for name, label in CONDITIONS:
        session, reference, index, iou = choice[name]
        image = read_frame(sessions[name], index)
        dark = float(image.mean()) < 20.0
        compared, steps = compared_image(image, session, reference, index, thickness=4, gain=6.0 if dark else 1.0)
        title = f"{label}: IoU {iou:.2f} on this frame" if steps["result"] is not None else f"{label}: no region found"
        if dark:
            title += " (image brightened x6 for display)"
        panels.append((compared, title))
    cv2.imwrite(str(FIGURES_DIR / "fig_conditions.png"), contact_sheet(panels, 2, (720, 405), scale=0.7))
    print("fig_conditions.png : one frame per condition")

    # 3. Distribution of Cr in the palm and in the background
    palm, background = cr_samples(sessions[STEPS_CONDITION])
    with open(FIGURES_DIR / "cr_histogram.csv", "w", newline="", encoding="utf-8") as csv_file:
        writer = csv.writer(csv_file)
        writer.writerow(["cr", "palm_percent", "background_percent"])
        for value in range(int(min(palm.min(), background.min())), int(max(palm.max(), background.max())) + 1):
            writer.writerow([value, f"{100 * float((palm == value).mean()):.2f}", f"{100 * float((background == value).mean()):.2f}"])
    print(f"cr_histogram.csv   : {len(palm)} palm pixels, {len(background)} background pixels ({sessions[STEPS_CONDITION].name})")
    print(f"  Cr >= {sc.CR_THRESHOLD} : {100 * float((palm >= sc.CR_THRESHOLD).mean()):.1f} % of the palm, "
          f"{100 * float((background >= sc.CR_THRESHOLD).mean()):.1f} % of the background")
    print(f"\nFigures saved to {FIGURES_DIR}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
