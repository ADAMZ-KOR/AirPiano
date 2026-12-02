"""Air Piano - Step 9b: noise reduction (lab 3 method) applied to the project.

Part A - as in lab 3, on a frame from the project:
    reference image X (sharp webcam frame, in greyscale)
    + Gaussian noise B of known variance  ->  noisy image Y = X + B
    then three filters with the same L x L neighbourhood: mean, median,
    adaptive. We measure the mean squared error (MSE) and the PSNR.

Part B - a question specific to the project: in the dark sessions, the
hand is not always detected. Does preprocessing the image (noise
filtering, brightness correction) improve detection by MediaPipe? The
dark videos are replayed with each preprocessing and the frames where
the hand is found are counted.

Usage (virtual environment activated):
    python noise_reduction.py
Results in results/noise_reduction.txt
"""

import sys
from pathlib import Path

import cv2
import numpy as np

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
RESULTS_DIR = BASE_DIR / "results"


# ------------------------------------------------------------------ filters

def mean_filter(image: np.ndarray, size: int) -> np.ndarray:
    """Low-pass filter: each pixel becomes the mean of its L x L neighbourhood."""
    return cv2.blur(image, (size, size))


def median_filter(image: np.ndarray, size: int) -> np.ndarray:
    """Non-linear filter: each pixel becomes the median of its L x L neighbourhood."""
    return cv2.medianBlur(image, size)


def adaptive_filter(image: np.ndarray, size: int, noise_variance=None) -> np.ndarray:
    """Adaptive filter from lab 3: Y_hat = mu + (sigma2 - nu2) / sigma2 * (Y - mu).

    mu and sigma2 are the local mean and variance (L x L neighbourhood),
    nu2 the noise variance (if unknown, the mean of the local variances).
    Where the image varies a lot (edge), sigma2 is large and the pixel is
    barely changed; in a uniform area, it is replaced by the mean.
    """
    y = image.astype(np.float64)
    mean = cv2.blur(y, (size, size))
    variance = np.maximum(cv2.blur(y * y, (size, size)) - mean ** 2, 0.0)
    if noise_variance is None:
        noise_variance = float(variance.mean())
    gain = np.maximum(variance - noise_variance, 0.0) / np.maximum(variance, 1e-9)
    return np.clip(mean + gain * (y - mean), 0, 255).astype(np.uint8)


def mse_and_psnr(image: np.ndarray, reference: np.ndarray) -> tuple:
    """Mean squared error and peak signal-to-noise ratio (dB), 8-bit images."""
    difference = image.astype(np.float64) - reference.astype(np.float64)
    mse = float(np.mean(difference ** 2))
    psnr = float("inf") if mse == 0 else 10.0 * np.log10(255.0 ** 2 / mse)
    return mse, psnr


def gamma_correction(image: np.ndarray, gamma: float) -> np.ndarray:
    """Brightens (gamma < 1) a dark image: output = 255 * (input / 255) ** gamma."""
    table = np.array([255.0 * (i / 255.0) ** gamma for i in range(256)]).clip(0, 255).astype(np.uint8)
    return cv2.LUT(image, table)


# ------------------------------------------------------------------- part A

def reference_image() -> np.ndarray:
    """A sharp frame from the project: middle of the first lit session, in greyscale."""
    for path in sorted(DATA_DIR.glob("session_*.mp4")):
        video = cv2.VideoCapture(str(path))
        n = int(video.get(cv2.CAP_PROP_FRAME_COUNT))
        video.set(cv2.CAP_PROP_POS_FRAMES, n // 2)
        ok, image = video.read()
        video.release()
        if ok and image.mean() > 40:   # dark sessions are excluded
            return cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    raise FileNotFoundError("No lit video in data/.")


def part_a(write) -> None:
    reference = reference_image()
    rng = np.random.default_rng(0)   # fixed seed: reproducible results
    write("== Part A: Gaussian noise added to a sharp frame from the project ==")
    write(f"Reference image: {reference.shape[1]} x {reference.shape[0]} pixels, greyscale")
    write()
    write(f"{'std dev':>10} {'L':>3} {'noisy':>10} {'mean':>10} {'median':>10} {'adaptive':>10}"
          "   (PSNR in dB, higher = better)")
    for std_dev in (10, 20, 30):
        noise = rng.normal(0.0, std_dev, reference.shape)
        noisy = np.clip(reference + noise, 0, 255).astype(np.uint8)
        _, noisy_psnr = mse_and_psnr(noisy, reference)
        for size in (3, 5, 7):
            psnr = [mse_and_psnr(f, reference)[1] for f in (
                mean_filter(noisy, size), median_filter(noisy, size),
                adaptive_filter(noisy, size, std_dev ** 2))]
            write(f"{std_dev:>10} {size:>3} {noisy_psnr:>10.2f} {psnr[0]:>10.2f} "
                  f"{psnr[1]:>10.2f} {psnr[2]:>10.2f}")
    write()


# ------------------------------------------------------------------- part B

def detection_rate(video_path: Path, preprocessing) -> tuple:
    """Replays a video through MediaPipe after preprocessing. Returns (frames with hand, frames)."""
    from hand_tracking import HandTracker

    tracker = HandTracker()
    video = cv2.VideoCapture(str(video_path))
    n = found = 0
    while True:
        ok, image = video.read()
        if not ok:
            break
        n += 1
        if tracker.detect(preprocessing(image)) is not None:
            found += 1
    video.release()
    tracker.close()
    return found, n


def per_channel(filter_function, size: int):
    """Applies a greyscale filter to each of the three channels of a colour image."""
    return lambda image: cv2.merge([filter_function(channel, size) for channel in cv2.split(image)])


def part_b(write) -> None:
    dark = []
    for path in sorted(DATA_DIR.glob("session_*.mp4")):
        video = cv2.VideoCapture(str(path))
        ok, image = video.read()
        video.release()
        if ok and image.mean() < 20:
            dark.append(path)
    write("== Part B: hand detection by MediaPipe on the dark sessions ==")
    if not dark:
        write("No dark session found in data/.")
        return
    write("Videos replayed: " + ", ".join(c.name for c in dark))
    write("(compressed videos: the rate without preprocessing may differ slightly from the one measured live)")
    write()

    preprocessings = [
        ("none", lambda image: image),
        ("mean 5 x 5", per_channel(mean_filter, 5)),
        ("median 5 x 5", per_channel(median_filter, 5)),
        ("adaptive 5 x 5", per_channel(adaptive_filter, 5)),
        ("gamma 0.4", lambda image: gamma_correction(image, 0.4)),
        ("gamma 0.4 then median 5 x 5", lambda image: per_channel(median_filter, 5)(gamma_correction(image, 0.4))),
    ]
    write(f"{'preprocessing':<30}" + "".join(f"{c.name[17:-4]:>20}" for c in dark) + f"{'overall':>12}")
    for name, function in preprocessings:
        results = [detection_rate(c, function) for c in dark]
        total_found = sum(r[0] for r in results)
        total = sum(r[1] for r in results)
        write(f"{name:<30}" + "".join(f"{100.0 * t / n:>19.1f}%" for t, n in results)
              + f"{100.0 * total_found / total:>11.1f}%")
    write()
    write("How to read: share of frames where MediaPipe detects a hand.")


def main() -> int:
    RESULTS_DIR.mkdir(exist_ok=True)
    lines = []

    def write(text: str = "") -> None:
        print(text, flush=True)
        lines.append(text)

    write("Air Piano - noise reduction")
    write()
    part_a(write)
    part_b(write)
    (RESULTS_DIR / "noise_reduction.txt").write_text("\n".join(lines) + "\n", encoding="utf-8")
    return 0


if __name__ == "__main__":
    sys.exit(main())
