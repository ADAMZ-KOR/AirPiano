"""Air Piano - Step 9a: classical hand segmentation, compared with the AI.

This study applies to the hand the pipeline seen in class (the one from
the "sea ice" mini-project):

    image -> YCbCr -> histogram -> thresholding -> morphology
          -> reference image and subtraction -> Prewitt contour
          -> measurement (area) -> "augmented reality" image -> sequence

Correspondence with the mini-project:
- whole ice area          <->  all visible skin (face, arm, hand);
- continent (reference)   <->  the skin that does not move (face, neck);
- sea ice                 <->  the hand, obtained by subtraction.

What is compared with the AI (MediaPipe Hands): only the LOCATION of the
hand. Segmentation gives a region and a contour; it does not give the 21
finger landmarks and therefore cannot recognise the pinch on its own.

Reference for the comparison: the bounding box of MediaPipe's 21
landmarks, recorded by collect_data.py. This is not hand-annotated ground
truth: it is the method used by the application.

Usage (virtual environment activated):
    python classical_segmentation.py
Results in the "results" folder.
"""

import csv
import sys
import time
from pathlib import Path

import cv2
import numpy as np

from features import load_session

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"

# Component used: the red chrominance Cr, on 8 bits.
# Threshold chosen after looking at the histograms of the project videos (25 November 2026,
# lamp lighting): the palm has a median Cr of 150, the background a Cr below 140 for
# 95 % of its pixels. The threshold is placed just above the background.
CR_THRESHOLD = 141

# For comparison: skin colour bounds of Chai and Ngan (IEEE Trans. CSVT, 1999),
# Cb from 77 to 127 and Cr from 133 to 173. On these videos, they also accept the wall.
CB_MIN, CB_MAX = 77, 127
CR_MIN, CR_MAX = 133, 173

KERNEL_SIZE = 7             # structuring element (7 x 7 ellipse) for opening and closing
MIN_AREA = 1500             # in pixels: below this, no hand is considered found
STATIC_THRESHOLD = 0.5      # a "skin" pixel in more than 50 % of the frames belongs to the reference
REFERENCE_DILATION = 15     # margin (pixels) around the reference, to absorb small head movements
BOX_MARGIN = 0.15           # the box of the 21 landmarks is enlarged by 15 %: the landmarks lie at the centre of the fingers

# Prewitt kernels ("advanced filtering" course).
PREWITT_H = np.array([[-1, 0, 1], [-1, 0, 1], [-1, 0, 1]], dtype=np.float32)
PREWITT_V = PREWITT_H.T


# ---------------------------------------------------------- classical pipeline

def ycbcr_components(image_bgr: np.ndarray) -> tuple:
    """Returns the three components Y (luminance), Cb and Cr (chrominances)."""
    ycrcb = cv2.cvtColor(image_bgr, cv2.COLOR_BGR2YCrCb)   # OpenCV stores them in the order Y, Cr, Cb
    return ycrcb[:, :, 0], ycrcb[:, :, 2], ycrcb[:, :, 1]


def skin_mask(image_bgr: np.ndarray) -> np.ndarray:
    """Binary image (0 or 255) obtained by thresholding the Cr component.

    Why Cr: skin contains more red than the background, and chrominance
    depends less on illumination than the luminance Y.
    Observed limits: an overexposed hand turns white and loses its
    chrominance; without light, the chrominances no longer carry any
    information and thresholding fails.
    """
    _, _, cr = ycbcr_components(image_bgr)
    return (cr >= CR_THRESHOLD).astype(np.uint8) * 255


def skin_mask_otsu(image_bgr: np.ndarray) -> np.ndarray:
    """Variant: Cr threshold chosen automatically by Otsu's method, frame by frame."""
    _, _, cr = ycbcr_components(image_bgr)
    _, mask = cv2.threshold(cr, 0, 255, cv2.THRESH_BINARY + cv2.THRESH_OTSU)
    return mask


def skin_mask_literature(image_bgr: np.ndarray) -> np.ndarray:
    """Variant: fixed bounds from the literature in the (Cb, Cr) plane."""
    _, cb, cr = ycbcr_components(image_bgr)
    mask = (cb >= CB_MIN) & (cb <= CB_MAX) & (cr >= CR_MIN) & (cr <= CR_MAX)
    return mask.astype(np.uint8) * 255


# The pipeline uses this function; main() replaces it to compare the variants.
MASK_METHODS = skin_mask


def morphological_filter(mask: np.ndarray, size: int = KERNEL_SIZE) -> np.ndarray:
    """Opening (removes isolated pixels) then closing (fills holes)."""
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (size, size))
    mask = cv2.morphologyEx(mask, cv2.MORPH_OPEN, element)
    return cv2.morphologyEx(mask, cv2.MORPH_CLOSE, element)


def static_skin_reference(video_path: Path, step: int = 5) -> np.ndarray:
    """Reference image: the skin that does not move (face, neck).

    This is the equivalent of the image of the continent without sea ice.
    Since there is no image "without the hand", it is computed: a pixel
    classified as "skin" in more than half of the frames of the sequence
    belongs to a still object. The result is dilated to tolerate small
    movements.
    """
    video = cv2.VideoCapture(str(video_path))
    total, n, index = None, 0, 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        if index % step == 0:
            mask = morphological_filter(MASK_METHODS(image)) > 0
            total = mask.astype(np.float32) if total is None else total + mask
            n += 1
        index += 1
    video.release()
    if total is None:
        raise ValueError(f"Unreadable video: {video_path.name}")
    static = ((total / n) > STATIC_THRESHOLD).astype(np.uint8) * 255
    element = cv2.getStructuringElement(cv2.MORPH_ELLIPSE,
                                        (2 * REFERENCE_DILATION + 1, 2 * REFERENCE_DILATION + 1))
    return cv2.dilate(static, element)


def largest_region(mask: np.ndarray):
    """Keeps the largest connected region. Returns (mask, area, box, centre) or None."""
    n, labels, stats, centres = cv2.connectedComponentsWithStats(mask, connectivity=8)
    if n <= 1:
        return None
    index = 1 + int(np.argmax(stats[1:, cv2.CC_STAT_AREA]))
    area = int(stats[index, cv2.CC_STAT_AREA])
    if area < MIN_AREA:
        return None
    x, y = stats[index, cv2.CC_STAT_LEFT], stats[index, cv2.CC_STAT_TOP]
    width, height = stats[index, cv2.CC_STAT_WIDTH], stats[index, cv2.CC_STAT_HEIGHT]
    region = (labels == index).astype(np.uint8) * 255
    return region, area, (float(x), float(y), float(x + width), float(y + height)), centres[index]


def prewitt_contour(mask: np.ndarray) -> np.ndarray:
    """Contour points of a binary image: non-zero Prewitt gradient magnitude."""
    image = (mask > 0).astype(np.float32)
    gh = cv2.filter2D(image, cv2.CV_32F, PREWITT_H)
    gv = cv2.filter2D(image, cv2.CV_32F, PREWITT_V)
    return np.sqrt(gh ** 2 + gv ** 2) > 0


def augmented_image(image_bgr: np.ndarray, region, contour, text: str = "") -> np.ndarray:
    """Overlays a transparent film on the region, its contour and a text on the image."""
    output = image_bgr.copy()
    if region is not None:
        film = output.copy()
        film[region > 0] = (120, 255, 120)
        output = cv2.addWeighted(film, 0.35, output, 0.65, 0.0)
        output[contour] = (0, 200, 0)
    if text:
        cv2.putText(output, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 0), 4, cv2.LINE_AA)
        cv2.putText(output, text, (15, 35), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (255, 255, 255), 2, cv2.LINE_AA)
    return output


def segment_hand(image_bgr: np.ndarray, reference: np.ndarray) -> dict:
    """Full pipeline on one frame. Returns the intermediate images and the result."""
    skin = MASK_METHODS(image_bgr)
    filtered_skin = morphological_filter(skin)
    moving = cv2.bitwise_and(filtered_skin, cv2.bitwise_not(reference))   # skin - reference
    moving = morphological_filter(moving)
    result = largest_region(moving)
    return {"skin": skin, "filtered_skin": filtered_skin, "moving": moving, "result": result}


# ------------------------------------------------------ comparison with the AI

def mediapipe_box(points_norm: np.ndarray, width: int, height: int) -> tuple:
    """Bounding box of MediaPipe's 21 landmarks, enlarged by a margin."""
    xs, ys = points_norm[:, 0] * width, points_norm[:, 1] * height
    x0, x1, y0, y1 = xs.min(), xs.max(), ys.min(), ys.max()
    mx, my = BOX_MARGIN * (x1 - x0), BOX_MARGIN * (y1 - y0)
    return (max(0.0, x0 - mx), max(0.0, y0 - my), min(width, x1 + mx), min(height, y1 + my))


def iou(a: tuple, b: tuple) -> float:
    """Overlap index of two boxes: area of the intersection / area of the union."""
    width = max(0.0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0.0, min(a[3], b[3]) - max(a[1], b[1]))
    intersection = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - intersection
    return intersection / union if union > 0 else 0.0


def process_session(csv_path: Path, save_video: bool = False) -> dict:
    """Applies the classical pipeline to a whole session and compares it with MediaPipe."""
    video_path = csv_path.with_suffix(".mp4")
    session = load_session(csv_path)
    reference = static_skin_reference(video_path)

    video = cv2.VideoCapture(str(video_path))
    video_out = None
    rows, durations = [], []
    index = 0
    while True:
        ok, image = video.read()
        if not ok or index >= len(session["t"]):
            break
        height, width = image.shape[:2]

        start = time.perf_counter()
        steps = segment_hand(image, reference)
        durations.append((time.perf_counter() - start) * 1000.0)
        result = steps["result"]

        hand_ai = bool(session["hand"][index])
        overlap = distance = float("nan")
        centre_in_region = False
        if hand_ai:
            points = session["points"][index]
            box_ai = mediapipe_box(points, width, height)
            centre_ai = np.array([(box_ai[0] + box_ai[2]) / 2, (box_ai[1] + box_ai[3]) / 2])
            size_ai = max(box_ai[2] - box_ai[0], box_ai[3] - box_ai[1])
            if result is not None:
                region, _, box, centre = result
                overlap = iou(box, box_ai)
                distance = float(np.linalg.norm(centre - centre_ai)) / size_ai
                cx, cy = int(min(centre_ai[0], width - 1)), int(min(centre_ai[1], height - 1))
                centre_in_region = bool(region[cy, cx] > 0)

        rows.append({
            "t": float(session["t"][index]), "hand_ai": int(hand_ai),
            "hand_classical": int(result is not None),
            "area": result[1] if result is not None else 0,
            "iou": overlap, "distance": distance, "centre_in_region": int(centre_in_region),
        })

        if save_video:
            if video_out is None:
                RESULTS_DIR.mkdir(exist_ok=True)
                video_out = cv2.VideoWriter(
                    str(RESULTS_DIR / (csv_path.stem + "_segmentation.mp4")),
                    cv2.VideoWriter_fourcc(*"mp4v"), 18.0, (width, height))
            if result is not None:
                augmented = augmented_image(image, result[0], prewitt_contour(result[0]),
                                            f"area: {result[1]} pixels")
            else:
                augmented = augmented_image(image, None, None, "no region")
            video_out.write(augmented)
        index += 1
    video.release()
    if video_out is not None:
        video_out.release()

    return {"name": csv_path.name, "type": session["type"], "rows": rows,
            "time_ms": float(np.median(durations)) if durations else float("nan")}


def summarize(session: dict) -> dict:
    """Indicators for a session, computed on the frames where MediaPipe sees the hand."""
    rows = session["rows"]
    with_ai = [row for row in rows if row["hand_ai"]]
    without_ai = [row for row in rows if not row["hand_ai"]]
    found = [row for row in with_ai if row["hand_classical"]]
    ious = np.array([row["iou"] for row in found])
    distances = np.array([row["distance"] for row in found])
    n = max(len(with_ai), 1)
    return {
        "frames": len(rows),
        "hand_ai": len(with_ai),
        "ai_rate": len(with_ai) / max(len(rows), 1),
        "region_found": len(found) / n,
        "median_iou": float(np.median(ious)) if len(ious) else float("nan"),
        "iou_above_05": float((ious > 0.5).sum()) / n,
        "centre_in_region": sum(row["centre_in_region"] for row in with_ai) / n,
        "median_distance": float(np.median(distances)) if len(distances) else float("nan"),
        "region_without_ai_hand": (sum(row["hand_classical"] for row in without_ai) / len(without_ai)
                                   if without_ai else float("nan")),
        "time_ms": session["time_ms"],
    }


def read_conditions() -> dict:
    conditions = {}
    record = DATA_DIR / "sessions.txt"
    if record.exists():
        for line in record.read_text(encoding="utf-8").splitlines():
            fields = [f.strip() for f in line.split("|")]
            if len(fields) >= 6:
                conditions[fields[0]] = fields[5] or "no note"
    return conditions


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    conditions = read_conditions()
    text = []

    def write(line: str = "") -> None:
        print(line)
        text.append(line)

    write("Air Piano - classical hand segmentation compared with MediaPipe Hands")
    write(f"Thresholding: Cr >= {CR_THRESHOLD}; structuring element {KERNEL_SIZE} x {KERNEL_SIZE}; "
          f"minimum area {MIN_AREA} pixels")
    write()
    write(f"{'session':<40} {'condition':<14} {'AI hand':>8} {'region':>8} {'med. IoU':>9} "
          f"{'IoU>0.5':>8} {'centre':>7} {'dist.':>6} {'false':>8} {'ms':>6}")

    paths = []
    with open(RESULTS_DIR / "classical_segmentation.csv", "w", newline="",
              encoding="utf-8") as csv_file:
        table = csv.writer(csv_file)
        table.writerow(["session", "condition", "t", "hand_ai", "hand_classical", "area", "iou",
                        "distance", "centre_in_region"])
        for csv_path in sorted(DATA_DIR.glob("session_*.csv")):
            if "interrupted" in csv_path.name:
                continue
            try:
                session = process_session(csv_path, save_video=True)
            except ValueError as error:
                write(f"{csv_path.name:<40} skipped ({error})")
                continue
            paths.append(csv_path)
            condition = conditions.get(csv_path.name, "no note")
            r = summarize(session)
            write(f"{csv_path.name[8:-4]:<40} {condition:<14} {100 * r['ai_rate']:>7.0f}% "
                  f"{100 * r['region_found']:>7.0f}% {r['median_iou']:>9.2f} "
                  f"{100 * r['iou_above_05']:>7.0f}% {100 * r['centre_in_region']:>6.0f}% "
                  f"{r['median_distance']:>6.2f} {100 * r['region_without_ai_hand']:>7.0f}% "
                  f"{r['time_ms']:>6.1f}")
            for row in session["rows"]:
                table.writerow([csv_path.name, condition, f"{row['t']:.3f}", row["hand_ai"],
                                row["hand_classical"], row["area"],
                                "" if np.isnan(row["iou"]) else f"{row['iou']:.3f}",
                                "" if np.isnan(row["distance"]) else f"{row['distance']:.3f}",
                                row["centre_in_region"]])

    write()
    write("How to read the columns (percentages computed on the frames where MediaPipe sees the hand):")
    write("  AI hand  : share of frames where MediaPipe detects the hand")
    write("  region   : share of these frames where the classical pipeline finds a region")
    write("  med. IoU : median overlap between the classical box and MediaPipe's box")
    write("  IoU>0.5  : share of frames where this overlap exceeds 0.5")
    write("  centre   : share of frames where the hand centre (MediaPipe) falls inside the region")
    write("  dist.    : median distance between the two centres, in hand sizes")
    write("  false    : share of frames WITHOUT a hand according to MediaPipe where the classical pipeline finds a region")
    write("  ms       : median time of the classical pipeline per frame, on this machine")

    # Comparison of ways to choose the threshold (same pipeline, only the binarisation changes).
    global MASK_METHODS
    write()
    write("Threshold choice: median overlap (IoU) per session, for three binarisations")
    write(f"{'binarisation':<34}" + "".join(f"{conditions.get(c.name, '?')[:12]:>14}" for c in paths))
    for name, function in [(f"Cr >= {CR_THRESHOLD} (chosen)", skin_mask),
                           ("Cr, Otsu threshold", skin_mask_otsu),
                           ("Cb/Cr bounds from literature", skin_mask_literature)]:
        MASK_METHODS = function
        values = [summarize(process_session(c))["median_iou"] for c in paths]
        write(f"{name:<34}" + "".join(f"{v:>14.2f}" for v in values))
    MASK_METHODS = skin_mask
    (RESULTS_DIR / "classical_segmentation.txt").write_text("\n".join(text) + "\n",
                                                            encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
