"""Air Piano - Step 8b: training and comparing the decision methods.

From the sessions recorded by collect_data.py ("data" folder), this
script:

1. measures the THRESHOLD method on its own;
2. trains a lightweight classifier and evaluates it on sessions it has
   never seen (cross-validation by recording condition);
3. compares the two in terms of events: pinches detected, missed,
   extra, unintended triggers;
4. chooses the classifier's probability threshold by NESTED
   cross-validation: for each held-out condition, the threshold is picked
   using the other conditions only, so the test data never sets it;
5. trains the final model on all sessions and saves it to
   pinch_model.json (used by air_piano.py --decision combined);
6. writes the details to training_results.txt, for the report.

Usage (virtual environment activated, scikit-learn installed):
    python train.py

How the examples are labelled
- "traps" sessions: no frame is a deliberate pinch (label 0).
- "pinches" sessions: one pinch was requested in each 2-second slot.
  In each slot, we locate the dip of the thumb-index measure: the frames
  in the dip are labelled 1, those where the hand is clearly open 0, and
  the transition frames are discarded.
  The bounds are RELATIVE to the slot (35 % and 65 % of the gap between
  the dip and the open hand), not the application's fixed threshold.

Limitation to keep in mind: the positive examples are located using the
same measure as the thresholds. The classifier therefore mainly learns
to tell a real pinch from a gesture that looks like one; it cannot
recover a pinch that the measure did not see.
"""

import json
import sys
from datetime import datetime
from pathlib import Path

import numpy as np

from features import NAMES, load_session, session_features
from classifier import PinchClassifier
from pinch import PinchDetector

BASE_DIR = Path(__file__).resolve().parent
DATA_DIR = BASE_DIR / "data"
MODEL_FILE = BASE_DIR / "pinch_model.json"
RESULTS_FILE = BASE_DIR / "training_results.txt"
AI_THRESHOLD = 0.5   # reference probability threshold, used for the comparison tables
# Candidate thresholds for the nested cross-validation (section 3 of the results).
THRESHOLD_GRID = (0.3, 0.4, 0.5, 0.6, 0.7, 0.8, 0.9)


# ------------------------------------------------------------------- data

def read_conditions() -> dict:
    """Maps each session file to its condition (the text given with --note)."""
    conditions = {}
    record = DATA_DIR / "sessions.txt"
    if record.exists():
        for line in record.read_text(encoding="utf-8").splitlines():
            fields = [f.strip() for f in line.split("|")]
            if len(fields) >= 6:
                conditions[fields[0]] = fields[5] or "no note"
    return conditions


def load_sessions() -> list:
    conditions = read_conditions()
    sessions = []
    for path in sorted(DATA_DIR.glob("session_*.csv")):
        if "interrupted" in path.name:
            continue
        session = load_session(path)
        if session["type"] not in ("pinches", "traps") or len(session["t"]) == 0:
            continue
        session["condition"] = conditions.get(path.name, "no note")
        session["X"] = session_features(session)
        session["y"] = label(session)
        sessions.append(session)
    return sessions


def label(session: dict) -> np.ndarray:
    """Label of each frame: 1 = deliberate pinch, 0 = other, -1 = discarded."""
    y = np.full(len(session["t"]), -1)
    measure = session["measure"]
    usable = (session["hand"] == 1) & (session["slot"] >= 0)
    if session["type"] == "traps":
        y[usable] = 0
        return y

    for slot in range(session["slot"].max() + 1):
        indices = np.flatnonzero((session["slot"] == slot) & (session["hand"] == 1))
        if len(indices) < 5:
            continue
        values = measure[indices]
        dip, open_level = np.nanmin(values), np.nanpercentile(values, 90)
        if open_level - dip < 0.25:
            continue   # no identifiable pinch in this slot: it is not used
        low_bound = dip + 0.35 * (open_level - dip)
        high_bound = dip + 0.65 * (open_level - dip)
        y[indices[values > high_bound]] = 0

        # Contiguous frames around the dip, as long as the measure stays low.
        centre = indices[np.nanargmin(values)]
        start = end = centre
        while start - 1 >= indices[0] and session["hand"][start - 1] and measure[start - 1] < low_bound:
            start -= 1
        while end + 1 <= indices[-1] and session["hand"][end + 1] and measure[end + 1] < low_bound:
            end += 1
        y[start:end + 1] = 1
    return y


# ------------------------------------------------------------- evaluation

def threshold_triggers(session: dict) -> np.ndarray:
    """Replays the application's state machine on a session. Returns the trigger frames."""
    detector = PinchDetector()
    frames = []
    for i, (instant, measure, present) in enumerate(
            zip(session["t"], session["measure"], session["hand"])):
        value = None if (not present or np.isnan(measure)) else float(measure)
        if detector.update(value, float(instant)):
            frames.append(i)
    frames = np.array(frames, dtype=int)
    return frames[session["slot"][frames] >= 0] if len(frames) else frames   # outside preparation


def count_events(session: dict, frames: np.ndarray) -> dict:
    """Counts the events of a session.

    Pinches session: a slot with at least one trigger is "detected", one
    without a trigger is "missed"; additional triggers are "extra".
    Traps session: every trigger is "unintended".
    """
    slots = session["slot"][frames] if len(frames) else np.array([], dtype=int)
    if session["type"] == "pinches":
        n = int(session["slot"].max()) + 1
        per_slot = np.array([(slots == k).sum() for k in range(n)])
        return {"requested": n, "detected": int((per_slot >= 1).sum()),
                "missed": int((per_slot == 0).sum()),
                "extra": int(np.maximum(per_slot - 1, 0).sum()), "unintended": 0}
    return {"requested": 0, "detected": 0, "missed": 0, "extra": 0,
            "unintended": int(len(slots))}


def add_up(summaries: list) -> dict:
    return {key: sum(s[key] for s in summaries) for key in summaries[0]}


def miss_causes(session: dict, frames: np.ndarray) -> list:
    """For each missed pinch, says whether hand tracking or the decision is to blame."""
    causes = []
    slots = session["slot"][frames] if len(frames) else np.array([], dtype=int)
    for slot in range(int(session["slot"].max()) + 1):
        if (slots == slot).any():
            continue
        inside = session["slot"] == slot
        presence = session["hand"][inside].mean()
        values = session["measure"][inside]
        dip = np.nanmin(values) if np.isfinite(values).any() else float("nan")
        if presence < 0.7:
            cause = "tracking: hand not detected for more than 30 % of the slot"
        elif not dip < PinchDetector().close_threshold:
            cause = "measure: never below the closing threshold"
        else:
            cause = "decision: below the threshold but not triggered (not re-armed or shifted)"
        causes.append((slot + 1, presence, dip, cause))
    return causes


# ------------------------------------------------------------ classifiers

def labelled_data(sessions: list):
    X = np.vstack([s["X"][s["y"] >= 0] for s in sessions])
    y = np.concatenate([s["y"][s["y"] >= 0] for s in sessions])
    return X, y


def model_factories() -> dict:
    """The models compared. Logistic regression is the one kept for the application."""
    from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
    from sklearn.linear_model import LogisticRegression
    from sklearn.pipeline import make_pipeline
    from sklearn.preprocessing import StandardScaler

    return {
        "logistic regression": lambda: make_pipeline(
            StandardScaler(),
            LogisticRegression(C=1.0, max_iter=2000, class_weight="balanced")),
        "random forest": lambda: RandomForestClassifier(
            n_estimators=100, max_depth=6, min_samples_leaf=5, class_weight="balanced",
            random_state=0),
        "gradient boosting": lambda: HistGradientBoostingClassifier(
            max_depth=4, max_iter=150, learning_rate=0.1, class_weight="balanced", random_state=0),
    }


def evaluate_combined(sessions: list, factory, threshold: float) -> tuple:
    """Thresholds + classifier approval, with cross-validation: each condition is held
    out in turn, and the model is trained on the others."""
    conditions = sorted({s["condition"] for s in sessions})
    summaries = {}
    for condition in conditions:
        training = [s for s in sessions if s["condition"] != condition]
        test = [s for s in sessions if s["condition"] == condition]
        X, y = labelled_data(training)
        if len(np.unique(y)) < 2:
            continue
        model = factory().fit(X, y)
        for session in test:
            frames = threshold_triggers(session)
            if len(frames):
                probabilities = model.predict_proba(session["X"][frames])[:, 1]
                frames = frames[probabilities > threshold]
            summaries[session["name"]] = count_events(session, frames)
    return add_up(list(summaries.values())), summaries


def event_scores(total: dict) -> tuple:
    """(TP, FP, FN, precision, recall, F1) of a total returned by add_up()."""
    tp, fp, fn = total["detected"], total["unintended"] + total["extra"], total["missed"]
    return (tp, fp, fn) + precision_recall_f1(tp, fp, fn)


def choose_threshold(sessions: list, factory) -> float:
    """Probability threshold of THRESHOLD_GRID with the best per-event F1, measured by
    cross-validation over the conditions of `sessions` (ties: the lowest threshold)."""
    best_f1, best_threshold = -1.0, None
    for threshold in THRESHOLD_GRID:
        total, _ = evaluate_combined(sessions, factory, threshold)
        f1 = event_scores(total)[5]
        if f1 > best_f1:
            best_f1, best_threshold = f1, threshold
    return best_threshold


def evaluate_nested(sessions: list, factory) -> tuple:
    """Thresholds + classifier with a probability threshold chosen by nested
    cross-validation. For each held-out condition, the threshold is chosen on the
    other conditions only (inner cross-validation), then the model trained on those
    conditions is applied to the held-out one with that threshold.
    Returns (total, {condition: threshold chosen})."""
    summaries, chosen = {}, {}
    for condition in sorted({s["condition"] for s in sessions}):
        training = [s for s in sessions if s["condition"] != condition]
        test = [s for s in sessions if s["condition"] == condition]
        X, y = labelled_data(training)
        if len(np.unique(y)) < 2:
            continue
        threshold = choose_threshold(training, factory)
        chosen[condition] = threshold
        model = factory().fit(X, y)
        for session in test:
            frames = threshold_triggers(session)
            if len(frames):
                frames = frames[model.predict_proba(session["X"][frames])[:, 1] > threshold]
            summaries[session["name"]] = count_events(session, frames)
    return add_up(list(summaries.values())), chosen


def out_of_sample_predictions(sessions: list, factory) -> tuple:
    """Frame-by-frame classifier probabilities, each condition being predicted by a
    model that has not seen it. Returns (labels, probabilities)."""
    labels, probabilities = [], []
    for condition in sorted({s["condition"] for s in sessions}):
        training = [s for s in sessions if s["condition"] != condition]
        test = [s for s in sessions if s["condition"] == condition]
        X, y = labelled_data(training)
        if len(np.unique(y)) < 2:
            continue
        model = factory().fit(X, y)
        X_test, y_test = labelled_data(test)
        labels.append(y_test)
        probabilities.append(model.predict_proba(X_test)[:, 1])
    return np.concatenate(labels), np.concatenate(probabilities)


def precision_recall_f1(tp: int, fp: int, fn: int) -> tuple:
    precision = tp / (tp + fp) if tp + fp else float("nan")
    recall = tp / (tp + fn) if tp + fn else float("nan")
    f1 = 2 * precision * recall / (precision + recall) if precision + recall else float("nan")
    return precision, recall, f1


# ------------------------------------------------------------------ script

def main() -> int:
    try:
        import sklearn
    except ImportError:
        print("scikit-learn is not installed. Run: pip install -r requirements.txt")
        return 1

    sessions = load_sessions()
    types = {s["type"] for s in sessions}
    conditions = sorted({s["condition"] for s in sessions})
    if types != {"pinches", "traps"}:
        print("At least one \"pinches\" session and one \"traps\" session are needed in data/.")
        return 1
    if len(conditions) < 2:
        print("At least two different conditions are needed (--note option of collect_data.py) "
              "to evaluate the model on sessions it has not seen.")
        return 1

    lines = []

    def write(text: str = "") -> None:
        print(text)
        lines.append(text)

    write(f"Air Piano - training run of {datetime.now():%d/%m/%Y %H:%M} "
          f"(scikit-learn {sklearn.__version__})")
    write()
    write("== Sessions used ==")
    for s in sessions:
        write(f"  {s['name']:<42} {s['type']:<11} condition \"{s['condition']}\": "
              f"{len(s['t'])} frames, hand detected {100 * s['hand'].mean():.0f} %, "
              f"{int((s['y'] == 1).sum())} positive frames, {int((s['y'] == 0).sum())} negative")
    # Total duration of trap gestures (excluding preparation), in minutes.
    trap_minutes = sum(float(np.ptp(s["t"][s["slot"] >= 0]))
                       for s in sessions if s["type"] == "traps") / 60.0

    # --- 1. Threshold method alone ---
    write()
    write("== 1. Threshold method alone ==")
    threshold_summaries = {}
    for s in sessions:
        frames = threshold_triggers(s)
        threshold_summaries[s["name"]] = b = count_events(s, frames)
        if s["type"] == "pinches":
            write(f"  {s['condition']:<16} pinches : {b['detected']}/{b['requested']} detected, "
                  f"{b['missed']} missed, {b['extra']} extra")
            for slot, presence, dip, cause in miss_causes(s, frames):
                write(f"      slot {slot:>2} missed (hand {100 * presence:3.0f} %, "
                      f"minimum measure {dip:.2f}) -> {cause}")
        else:
            write(f"  {s['condition']:<16} traps   : {b['unintended']} unintended triggers")
    threshold_total = add_up(list(threshold_summaries.values()))

    # --- 2. Thresholds + classifier, with cross-validation ---
    write()
    write(f"== 2. Thresholds + classifier approval (probability > {AI_THRESHOLD}) ==")
    write(f"Cross-validation: {len(conditions)} conditions, each held out in turn.")
    totals = {"thresholds only": threshold_total}
    for name, factory in model_factories().items():
        totals[f"thresholds + {name}"], _ = evaluate_combined(sessions, factory, AI_THRESHOLD)

    write()
    write(f"  {'method':<34} {'detected':>9} {'missed':>8} {'extra':>8} {'unintended':>14}")
    for name, t in totals.items():
        write(f"  {name:<34} {t['detected']:>5}/{t['requested']:<3} {t['missed']:>8} "
              f"{t['extra']:>8} {t['unintended']:>14}")
    write(f"  (traps: {trap_minutes:.1f} minutes of gestures in total)")

    # The same results with the course vocabulary. An "event" is a note.
    # TP: pinch requested and played. FN: pinch requested and missed.
    # FP: note played without a requested pinch (during a trap, or an extra note).
    # There are no true negatives to count: a "non-event" cannot be counted.
    write()
    write("  As precision / recall / F1 (per event):")
    write(f"  {'method':<34} {'TP':>4} {'FP':>4} {'FN':>4} {'precision':>10} {'recall':>8} {'F1':>6}")
    for name, t in totals.items():
        tp, fp, fn = t["detected"], t["unintended"] + t["extra"], t["missed"]
        precision, recall, f1 = precision_recall_f1(tp, fp, fn)
        write(f"  {name:<34} {tp:>4} {fp:>4} {fn:>4} {precision:>10.2f} {recall:>8.2f} {f1:>6.2f}")

    write()
    write("  Logistic regression by probability threshold:")
    lr_factory = model_factories()["logistic regression"]
    for threshold in (0.3, 0.5, 0.7, 0.9):
        t, _ = evaluate_combined(sessions, lr_factory, threshold)
        write(f"    p > {threshold:.1f} : {t['detected']}/{t['requested']} detected, "
              f"{t['unintended']} unintended")

    # Frame-by-frame confusion matrix (as in the course notebook), out of sample.
    y_true, proba = out_of_sample_predictions(sessions, lr_factory)
    y_pred = (proba > AI_THRESHOLD).astype(int)
    tn = int(((y_true == 0) & (y_pred == 0)).sum())
    fp = int(((y_true == 0) & (y_pred == 1)).sum())
    fn = int(((y_true == 1) & (y_pred == 0)).sum())
    tp = int(((y_true == 1) & (y_pred == 1)).sum())
    precision, recall, f1 = precision_recall_f1(tp, fp, fn)
    write()
    write(f"  Logistic regression, frame by frame, out of sample (threshold {AI_THRESHOLD}):")
    write("    confusion matrix           pred. 0    pred. 1")
    write(f"    actual 0 (other)         {tn:>9} {fp:>10}")
    write(f"    actual 1 (pinch)         {fn:>9} {tp:>10}")
    write(f"    precision {precision:.2f}, recall {recall:.2f}, F1 {f1:.2f}, "
          f"accuracy {(tp + tn) / len(y_true):.3f}")
    write(f"    (imbalanced classes: {int((y_true == 1).sum())} positive frames out of "
          f"{len(y_true)}; accuracy alone would be misleading)")

    # --- 3. Probability threshold chosen by nested cross-validation ---
    nested_total, chosen = evaluate_nested(sessions, lr_factory)
    final_threshold = choose_threshold(sessions, lr_factory)
    write()
    write("== 3. Logistic regression with a threshold chosen by nested cross-validation ==")
    write("  For each held-out condition, the probability threshold is the one with the best")
    write("  per-event F1 on the OTHER conditions (inner cross-validation, candidates "
          f"{', '.join(f'{t:.1f}' for t in THRESHOLD_GRID)}).")
    write("  The held-out condition is never used to choose its own threshold.")
    for condition, threshold in chosen.items():
        write(f"    held out {condition:<16} threshold chosen {threshold:.1f}")
    write()
    write(f"  {'method':<34} {'TP':>4} {'FP':>4} {'FN':>4} {'precision':>10} {'recall':>8} {'F1':>6}")
    for name, t in (("thresholds only", threshold_total),
                    (f"thresholds + LR, p > {AI_THRESHOLD}", totals["thresholds + logistic regression"]),
                    ("thresholds + LR, nested threshold", nested_total)):
        tp, fp, fn, precision, recall, f1 = event_scores(t)
        write(f"  {name:<34} {tp:>4} {fp:>4} {fn:>4} {precision:>10.2f} {recall:>8.2f} {f1:>6.2f}")
    write(f"  (nested threshold: {nested_total['unintended']} note(s) during traps, "
          f"{nested_total['extra']} extra notes in a pinch slot)")
    write(f"  Threshold for the application, chosen the same way on all {len(conditions)} conditions: "
          f"{final_threshold:.1f}")

    # --- 4. Final model: logistic regression on all sessions ---
    X, y = labelled_data(sessions)
    pipeline = lr_factory().fit(X, y)
    scaler, regression = pipeline[0], pipeline[-1]
    model = {
        "type": "logistic_regression",
        "date": datetime.now().isoformat(timespec="seconds"),
        "features": NAMES,
        "means": scaler.mean_.tolist(),
        "stds": scaler.scale_.tolist(),
        "weights": regression.coef_[0].tolist(),
        "bias": float(regression.intercept_[0]),
        "threshold": final_threshold,
        "n_positive_frames": int((y == 1).sum()),
        "n_negative_frames": int((y == 0).sum()),
    }
    MODEL_FILE.write_text(json.dumps(model, indent=2), encoding="utf-8")

    # Check: does the application's NumPy computation give the same result as scikit-learn?
    classifier = PinchClassifier.load(MODEL_FILE)
    expected = pipeline.predict_proba(X[:200])[:, 1]
    obtained = np.array([classifier.probability(x) for x in X[:200]])
    max_gap = float(np.max(np.abs(expected - obtained)))

    write()
    write("== 4. Final model (logistic regression, all sessions) ==")
    write(f"  {int((y == 1).sum())} positive frames, {int((y == 0).sum())} negative frames")
    write("  Weights of the standardised features (most influential first):")
    for j in np.argsort(-np.abs(regression.coef_[0])):
        write(f"    {NAMES[j]:<26} {regression.coef_[0][j]:+.2f}")
    write(f"  Maximum gap between scikit-learn and the application's computation: {max_gap:.2e}")
    write(f"  Probability threshold saved with the model: {final_threshold:.1f}")
    write(f"  Model saved: {MODEL_FILE.name}")

    RESULTS_FILE.write_text("\n".join(lines) + "\n", encoding="utf-8")
    print(f"\nResults saved to {RESULTS_FILE.name}")
    return 0


if __name__ == "__main__":
    sys.exit(main())
