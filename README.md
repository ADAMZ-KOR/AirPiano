# Air Piano

A seven-key virtual piano (Do to Si) played with one hand in front of the webcam:
the index finger chooses the key, a thumb-index pinch plays the note.

Project for the "Digital Image Processing" course, ESAIP Ing4 S7, 2026.
Author: Adem Bennour.

Processing chain: 1280 × 720 webcam frame → resized to 960 × 540 and mirrored
→ 21 hand landmarks (MediaPipe Hands) → on one side the index tip, 1€ filter
and key choice with hysteresis; on the other the pinch measure, a
two-threshold state machine, then an optional classifier → synthesised note.

Everything runs on the Mac alone: built-in webcam and speakers, no Internet
and no external hardware.

The project report is `air_piano_report.pdf` (28 pages) and the A1 poster is
`air_piano_poster.pdf`.

## Installation (macOS, Python 3.12)

    python3.12 -m venv .venv
    source .venv/bin/activate
    pip install -r requirements.txt
    python steps/step1_check_env.py      # checks the versions

mediapipe 0.10.21 is the last release available for Intel Macs: do not
upgrade it. It requires numpy < 2 and itself installs opencv-contrib-python
and sounddevice.

## Running the application

    python air_piano.py                       # decision by thresholds
    python air_piano.py --decision combined   # thresholds + classifier approval

Keys (video window in front): `m` free / learning mode, `1`-`3` melody,
`i` classifier, `c` calibrate, `r` default zone, `d` details, `q` quit.

Other options: `--close-threshold`, `--open-threshold`, `--closing-frames`,
`--delay` (selection delay, default 0.10 s), `--ai-threshold`, `--complexity`,
`--fps`, `--direct-read`, `--camera`, `--volume`. `python air_piano.py --help`
describes them.

Each run writes a frame-by-frame log in `logs/` (`--no-log` to skip it).
No image is saved.

## Reproducing the report's results

The studies start from the 8 sessions in `data/`, without the webcam. Suggested order:

| command | measured time | produces |
|---|---|---|
| `python classical_segmentation.py` | 3 min 40 s | `results/classical_segmentation.txt` and `.csv`, videos `results/*_segmentation.mp4` |
| `python noise_reduction.py` | 10 min | `results/noise_reduction.txt` |
| `python train.py` | 20 s | `training_results.txt`, `pinch_model.json` (used by the application) |
| `python report_figures.py` | 45 s | `results/figures/fig_steps.png`, `fig_conditions.png`, `cr_histogram.csv` |

Times measured on 26/11/2026 on a MacBook Pro Intel Core i7-8559U (order of
magnitude: they vary with the machine's load).

Random seeds are fixed: the result tables reproduce identically. Only the
per-frame durations vary from one run to the next.

Note: these scripts use every session listed in `data/sessions.txt`. A new
recording (`python collect_data.py pinches` or `traps`) therefore changes the results.

`results/figures/fig_interface.png` and `fig_refused.png` are not produced by a
script: they are screenshots of the application taken on 25 November 2026,
cropped to the window, so they show the French interface labels of that time.
The original full-screen captures are not in the folder, so these two images
cannot be reproduced by `report_figures.py`.

The report's real-time figures (frames per second, delay from frame to play
order) come from the playing logs of 25 November in `logs/`, not from a study
script: rerunning the studies does not reproduce them.

## Layout

- Report and poster: `air_piano_report.pdf`, `air_piano_poster.pdf`
- Application: `air_piano.py`, `camera.py`, `hand_tracking.py`, `smoothing.py`,
  `keyboard.py`, `pinch.py`, `sound.py`, `learning.py`, `display.py`,
  `calibration.json`
- Decision layer: `features.py`, `classifier.py`, `pinch_model.json`,
  `collect_data.py`, `train.py`, `training_results.txt`
- Course studies: `classical_segmentation.py` (YCbCr chain, thresholding,
  morphology, subtraction, Prewitt), `noise_reduction.py` (mean, median,
  adaptive filters, PSNR), `report_figures.py`
- `steps/`: scripts of development steps 1 to 5, kept as a record
- `data/`: 8 sessions from 25/11/2026 (CSV of the 21 points + video), 4 conditions
  (lamp normal, dark normal, lamp close, lamp far) × pinches / traps.
  `session_20261125_174538_traps.mp4` is unreadable; its CSV is still used
  by `train.py`.
- `logs/`: frame-by-frame logs of the application
- `results/`: outputs of the studies and the report's figures

The code, data and results were translated from French to English on
2 December 2026; file names, column names and values changed, the numbers did not.

## Known limits

One user and one evening of recordings. Neither key-selection accuracy nor the
gesture-to-sound delay measured with an external reference has been measured
yet (see the report).
