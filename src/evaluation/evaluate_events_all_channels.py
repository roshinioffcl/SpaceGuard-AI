import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.statistical_detector import detect_anomalies
from src.detection.event_manager import group_anomaly_events
from src.evaluation.one_to_one_event_evaluation import (
    calculate_event_metrics,
    calculate_iou,
)


DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

LABEL_PATH = "data/external/labeled_anomalies.csv"
OUTPUT_DIR = Path("experiments")
OUTPUT_DIR.mkdir(parents=True, exist_ok=True)

# Detector settings: keep unchanged across all experiments.
WINDOW_SIZE = 30
PERCENTILE = 99

# Event grouping settings.
# MAX_GAP is the only experimental variable.
# Usage: python -m src.evaluation.evaluate_events_all_channels 5
MAX_GAP = int(sys.argv[1]) if len(sys.argv) > 1 else 0
print("DEBUG: MAX_GAP =", MAX_GAP)
MIN_DURATION = 3

# First valid statistical score is at test index 59.
VALID_START = 59


def calculate_point_metrics(actual, predicted):
    tp = int(np.sum(actual & predicted))
    fp = int(np.sum(~actual & predicted))
    fn = int(np.sum(actual & ~predicted))
    tn = int(np.sum(~actual & ~predicted))

    precision = tp / (tp + fp) if tp + fp else 0
    recall = tp / (tp + fn) if tp + fn else 0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0
    )

    return {
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": precision,
        "recall": recall,
        "f1": f1,
    }


labels = pd.read_csv(LABEL_PATH)

# P-2 has conflicting annotation rows, so exclude it.
labels = labels[labels["chan_id"] != "P-2"]
labels = labels.drop_duplicates(subset=["chan_id"])

channel_results = []
event_details = []
skipped = []

total_detected_events = 0
total_matched_detected_events = 0
total_labelled_intervals = 0
total_matched_labelled_intervals = 0

total_point_tp = 0
total_point_fp = 0
total_point_fn = 0
total_point_tn = 0

# One-to-one (IoU) evaluation accumulators.
IOU_THRESHOLDS = [0.10, 0.25, 0.50]

event_totals = {
    threshold: {
        "tp": 0,
        "fp": 0,
        "fn": 0,
    }
    for threshold in IOU_THRESHOLDS
}

one_to_one_channel_results = []
one_to_one_match_details = []

# Channels selected for detailed event investigation.
DIAGNOSTIC_CHANNELS = {"D-4", "D-3", "E-6", "G-2"}

# Stores every detected event, including unmatched events.
diagnostic_event_rows = []


for _, row in labels.iterrows():

    channel = row["chan_id"]

    try:
        train = np.load(
            DATA_PATH / "train" / f"{channel}.npy"
        )

        test = np.load(
            DATA_PATH / "test" / f"{channel}.npy"
        )

        split = int(len(train) * 0.8)
        validation = train[split:]

        if len(validation) < 4 * WINDOW_SIZE:
            skipped.append((channel, "short validation"))
            continue

        # Run the statistical detector.
        result = detect_anomalies(
            validation_telemetry=validation,
            test_telemetry=test,
            window_size=WINDOW_SIZE,
            percentile=PERCENTILE,
        )

        flags = np.asarray(
            result["anomaly_flags"],
            dtype=bool
        )

        if len(flags) != len(test):
            skipped.append(
                (channel, "prediction length mismatch")
            )
            continue

        # Load labelled anomaly intervals.
        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        actual = np.zeros(len(test), dtype=bool)

        for start, end in intervals:
            actual[start:end + 1] = True

        # Evaluate only the common valid region.
        actual_eval = actual[VALID_START:]
        flags_eval = flags[VALID_START:]

        point_metrics = calculate_point_metrics(
            actual_eval,
            flags_eval
        )

        # Group alerts into events.
        # All per-point arrays must be sliced to the same valid region
        # as flags_eval, otherwise scores and features are misaligned.
        detected_events = group_anomaly_events(
            anomaly_flags=flags_eval,
            anomaly_scores=np.asarray(
                result["anomaly_scores"]
            )[VALID_START:],
            dominant_features=np.asarray(
                result["dominant_features"]
            )[VALID_START:],
            dominant_signals=np.asarray(
                result["dominant_signals"]
            )[VALID_START:],
            contributing_features=np.asarray(
                result["contributing_features"]
            )[VALID_START:],
            max_gap=MAX_GAP,
            min_duration=MIN_DURATION,
        )

        # Convert event positions back to original test indices.
        for event in detected_events:
            event["start"] += VALID_START
            event["end"] += VALID_START

        # ==========================================
        # DETAILED EVENT DIAGNOSTICS
        # ==========================================
        if channel in DIAGNOSTIC_CHANNELS:

            labelled_events_for_diagnostics = [
                {
                    "start": int(start),
                    "end": int(end),
                }
                for start, end in intervals
            ]

            for event_index, event in enumerate(detected_events):

                # IoU against every NASA-labelled interval.
                event_ious = [
                    calculate_iou(event, label)
                    for label in labelled_events_for_diagnostics
                ]

                if event_ious:
                    best_label_index = int(np.argmax(event_ious))
                    best_iou = float(event_ious[best_label_index])
                else:
                    best_label_index = -1
                    best_iou = 0.0

                # All labelled intervals that overlap this event.
                overlapping_labels = [
                    index
                    for index, iou in enumerate(event_ious)
                    if iou > 0
                ]

                diagnostic_event_rows.append({
                    "channel": channel,
                    "event_index": event_index,

                    # Event boundaries.
                    "event_start": event["start"],
                    "event_end": event["end"],
                    "duration": event["duration"],
                    "anomaly_points": event["anomaly_points"],

                    # Event density.
                    "event_density": (
                        event["anomaly_points"] / event["duration"]
                        if event["duration"] else 0
                    ),

                    # Anomaly scores.
                    "mean_score": event.get("mean_score", np.nan),
                    "max_score": event.get("max_score", np.nan),

                    # Dominant telemetry feature.
                    "dominant_feature": event.get(
                        "dominant_feature", -1
                    ),
                    "dominant_signal": event.get(
                        "dominant_signal", "unknown"
                    ),

                    # Number of contributing features.
                    "mean_contributing_features": event.get(
                        "mean_contributing_features", np.nan
                    ),
                    "max_contributing_features": event.get(
                        "max_contributing_features", np.nan
                    ),

                    # Matching information.
                    "best_label_index": best_label_index,
                    "best_iou": best_iou,
                    "overlapping_label_indices": str(
                        overlapping_labels
                    ),

                    "matched_iou_010": best_iou >= 0.10,
                    "matched_iou_025": best_iou >= 0.25,
                    "matched_iou_050": best_iou >= 0.50,
                })

        matched_event_count = 0
        matched_interval_count = 0

        # Match detected events with NASA-labelled intervals.
        for event_index, event in enumerate(detected_events):

            event_matched = False

            for label_index, (label_start, label_end) in enumerate(
                intervals
            ):

                overlap_start = max(
                    event["start"],
                    label_start
                )

                overlap_end = min(
                    event["end"],
                    label_end
                )

                overlaps = overlap_start <= overlap_end

                if overlaps:
                    event_matched = True

                    event_details.append({
                        "channel": channel,
                        "event_start": event["start"],
                        "event_end": event["end"],
                        "event_duration": event["duration"],
                        "anomaly_points": event["anomaly_points"],
                        "event_density": (
                            event["anomaly_points"] / event["duration"]
                            if event["duration"] else 0
                        ),
                        "label_start": label_start,
                        "label_end": label_end,
                        "overlap_points": (
                            overlap_end - overlap_start + 1
                        ),
                        "event_index": event_index,
                        "label_index": label_index,
                    })

            if event_matched:
                matched_event_count += 1

        # Count each labelled interval once if at least one
        # detected event overlaps it.
        for label_start, label_end in intervals:

            if any(
                event["start"] <= label_end
                and event["end"] >= label_start
                for event in detected_events
            ):
                matched_interval_count += 1

        # ==========================================
        # ONE-TO-ONE EVENT EVALUATION
        # ==========================================
        labelled_events = [
            {
                "start": int(start),
                "end": int(end),
            }
            for start, end in intervals
        ]

        for threshold in IOU_THRESHOLDS:

            one_to_one = calculate_event_metrics(
                detected_events=detected_events,
                labelled_intervals=labelled_events,
                min_iou=threshold,
            )

            # Accumulate counts across all channels.
            event_totals[threshold]["tp"] += one_to_one["true_positives"]
            event_totals[threshold]["fp"] += one_to_one["false_positives"]
            event_totals[threshold]["fn"] += one_to_one["false_negatives"]

            # Save per-channel metrics.
            one_to_one_channel_results.append({
                "channel": channel,
                "iou_threshold": threshold,
                "detected_events": len(detected_events),
                "labelled_intervals": len(labelled_events),
                "tp": one_to_one["true_positives"],
                "fp": one_to_one["false_positives"],
                "fn": one_to_one["false_negatives"],
                "precision": one_to_one["precision"],
                "recall": one_to_one["recall"],
                "f1": one_to_one["f1"],
                "mean_iou": one_to_one["mean_iou"],
            })

            # Save each accepted match.
            for match in one_to_one["matches"]:
                matched_event = detected_events[match["event_index"]]
                matched_label = labelled_events[match["label_index"]]

                one_to_one_match_details.append({
                    "channel": channel,
                    "iou_threshold": threshold,
                    "event_index": match["event_index"],
                    "label_index": match["label_index"],
                    "event_start": matched_event["start"],
                    "event_end": matched_event["end"],
                    "label_start": matched_label["start"],
                    "label_end": matched_label["end"],
                    "iou": match["iou"],
                })

        total_detected_events += len(detected_events)
        total_matched_detected_events += matched_event_count

        total_labelled_intervals += len(intervals)
        total_matched_labelled_intervals += matched_interval_count

        total_point_tp += point_metrics["tp"]
        total_point_fp += point_metrics["fp"]
        total_point_fn += point_metrics["fn"]
        total_point_tn += point_metrics["tn"]

        channel_results.append({
            "channel": channel,
            "spacecraft": row["spacecraft"],
            "labelled_intervals": len(intervals),
            "detected_events": len(detected_events),
            "matched_detected_events": matched_event_count,
            "unmatched_detected_events": (
                len(detected_events) - matched_event_count
            ),
            "matched_labelled_intervals": matched_interval_count,
            "event_precision": (
                matched_event_count / len(detected_events)
                if detected_events else 0
            ),
            "event_recall": (
                matched_interval_count / len(intervals)
                if intervals else 0
            ),
            "point_precision": point_metrics["precision"],
            "point_recall": point_metrics["recall"],
            "point_f1": point_metrics["f1"],
        })

    except Exception as error:
        skipped.append((channel, repr(error)))


# Aggregate event-level metrics.
event_precision = (
    total_matched_detected_events / total_detected_events
    if total_detected_events else 0
)

event_recall = (
    total_matched_labelled_intervals / total_labelled_intervals
    if total_labelled_intervals else 0
)

# Aggregate point-level metrics.
point_precision = (
    total_point_tp / (total_point_tp + total_point_fp)
    if total_point_tp + total_point_fp else 0
)

point_recall = (
    total_point_tp / (total_point_tp + total_point_fn)
    if total_point_tp + total_point_fn else 0
)

point_f1 = (
    2 * point_precision * point_recall
    / (point_precision + point_recall)
    if point_precision + point_recall else 0
)


print("========== ALL-CHANNEL EVENT EVALUATION ==========")

print("\nSETTINGS")
print("WINDOW_SIZE:", WINDOW_SIZE)
print("PERCENTILE:", PERCENTILE)
print("MAX_GAP:", MAX_GAP)
print("MIN_DURATION:", MIN_DURATION)

print("\nSuccessfully evaluated:", len(channel_results))
print("Skipped:", len(skipped))

print("\nEVENT-LEVEL METRICS (any-overlap matching)")
print("Total labelled intervals:", total_labelled_intervals)
print("Total detected events:", total_detected_events)
print("Matched detected events:", total_matched_detected_events)
print(
    "Unmatched detected events:",
    total_detected_events - total_matched_detected_events
)
print("Matched labelled intervals:", total_matched_labelled_intervals)
print("Event precision:", round(event_precision, 4))
print("Event recall:", round(event_recall, 4))

print("\nPOINT-LEVEL METRICS")
print("TP:", total_point_tp)
print("FP:", total_point_fp)
print("FN:", total_point_fn)
print("TN:", total_point_tn)
print("Point precision:", round(point_precision, 4))
print("Point recall:", round(point_recall, 4))
print("Point F1:", round(point_f1, 4))


# ==========================================
# ONE-TO-ONE EVENT METRICS SUMMARY
# ==========================================
print("\n========== ONE-TO-ONE EVENT EVALUATION ==========")

one_to_one_summary_lines = []

for threshold in IOU_THRESHOLDS:

    counts = event_totals[threshold]

    tp = counts["tp"]
    fp = counts["fp"]
    fn = counts["fn"]

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
    )

    print(f"\nIoU threshold: {threshold:.2f}")
    print(f"TP: {tp}")
    print(f"FP: {fp}")
    print(f"FN: {fn}")
    print(f"Precision: {precision:.4f}")
    print(f"Recall: {recall:.4f}")
    print(f"F1: {f1:.4f}")

    one_to_one_summary_lines.append(
        f"ONE2ONE gap={MAX_GAP} iou={threshold:.2f} | "
        f"tp={tp} fp={fp} fn={fn} "
        f"prec={precision:.4f} rec={recall:.4f} f1={f1:.4f}"
    )

# Save detailed one-to-one results (one file per gap setting).
pd.DataFrame(one_to_one_channel_results).to_csv(
    OUTPUT_DIR / f"one_to_one_channel_results_gap{MAX_GAP}.csv",
    index=False,
)

pd.DataFrame(one_to_one_match_details).to_csv(
    OUTPUT_DIR / f"one_to_one_match_details_gap{MAX_GAP}.csv",
    index=False,
)


if channel_results:
    results_df = pd.DataFrame(channel_results)

    results_df.to_csv(
        OUTPUT_DIR / f"all_channel_event_results_gap{MAX_GAP}.csv",
        index=False
    )

    print("\nPER-CHANNEL EVENT RESULTS")
    print(
        results_df[
            [
                "channel",
                "labelled_intervals",
                "detected_events",
                "matched_detected_events",
                "matched_labelled_intervals",
                "event_precision",
                "event_recall",
                "point_f1",
            ]
        ].head(15).to_string(index=False)
    )

if event_details:
    pd.DataFrame(event_details).to_csv(
        OUTPUT_DIR / f"all_channel_event_matches_gap{MAX_GAP}.csv",
        index=False
    )

    print("\nSaved event matching details.")


# ==========================================
# SAVE DETAILED EVENT DIAGNOSTICS
# ==========================================
diagnostic_df = pd.DataFrame(diagnostic_event_rows)

diagnostic_path = (
    OUTPUT_DIR
    / f"selected_channel_event_diagnostics_gap{MAX_GAP}.csv"
)

diagnostic_df.to_csv(diagnostic_path, index=False)

print(f"\nSaved {len(diagnostic_df)} diagnostic events to:")
print(diagnostic_path)


if skipped:
    print("\nSKIPPED CHANNELS")

    for channel, reason in skipped:
        print(channel, "-", reason)

print(
    f"\nSUMMARY gap={MAX_GAP} | "
    f"events={total_detected_events} "
    f"matched={total_matched_detected_events} "
    f"unmatched={total_detected_events - total_matched_detected_events} "
    f"labelled_matched={total_matched_labelled_intervals}/"
    f"{total_labelled_intervals} "
    f"ev_prec={event_precision:.4f} ev_rec={event_recall:.4f} "
    f"pt_prec={point_precision:.4f} pt_rec={point_recall:.4f} "
    f"pt_f1={point_f1:.4f}"
)

for line in one_to_one_summary_lines:
    print(line)

print("\n========== COMPLETE ==========")