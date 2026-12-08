
import ast
import sys
from pathlib import Path

import numpy as np
import pandas as pd


# Make the detection module importable.
PROJECT_ROOT = Path(__file__).resolve().parents[2]
DETECTION_PATH = PROJECT_ROOT / "src" / "detection"

sys.path.insert(0, str(DETECTION_PATH))

from statistical_detector import detect_anomalies


# Dataset paths.
DATA_PATH = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_PATH = DATA_PATH / "train"
TEST_PATH = DATA_PATH / "test"

LABEL_PATH = PROJECT_ROOT / "data" / "external" / "labeled_anomalies.csv"

OUTPUT_PATH = (
    PROJECT_ROOT
    / "experiments"
    / "all_channel_multivariate_results_p95.csv"
)

WINDOW_SIZE = 30
PERCENTILE = 95


def calculate_metrics(actual, predicted):

    tp = int(np.sum((actual == 1) & (predicted == 1)))
    fp = int(np.sum((actual == 0) & (predicted == 1)))
    fn = int(np.sum((actual == 1) & (predicted == 0)))
    tn = int(np.sum((actual == 0) & (predicted == 0)))

    precision = tp / (tp + fp) if tp + fp else 0.0
    recall = tp / (tp + fn) if tp + fn else 0.0

    f1 = (
        2 * precision * recall / (precision + recall)
        if precision + recall else 0.0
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


# Load NASA annotations.
labels = pd.read_csv(LABEL_PATH)

# Exclude channels with conflicting duplicate annotation rows.
duplicate_channels = labels.loc[
    labels.duplicated("chan_id", keep=False),
    "chan_id"
].unique()

print("Channels excluded due to duplicate annotations:",
      list(duplicate_channels))

results = []
errors = []

for _, row in labels.iterrows():

    channel = row["chan_id"]
    spacecraft = row["spacecraft"]

    if channel in duplicate_channels:
        continue

    print(f"\nEvaluating {channel} ({spacecraft})")

    try:

        train = np.load(TRAIN_PATH / f"{channel}.npy")
        test = np.load(TEST_PATH / f"{channel}.npy")

        if train.ndim != 2 or test.ndim != 2:
            raise ValueError("Telemetry must be two-dimensional")

        if train.shape[1] != test.shape[1]:
            raise ValueError("Train/test feature counts differ")

        validation_size = int(len(train) * 0.20)
        validation = train[-validation_size:]

        if len(validation) < 4 * WINDOW_SIZE:
            raise ValueError(
                f"Insufficient validation data: {len(validation)}"
            )

        # Run the multivariate statistical detector.
        detection = detect_anomalies(
            validation,
            test,
            window_size=WINDOW_SIZE,
            percentile=PERCENTILE
        )

        predicted = detection["anomaly_flags"].astype(int)

        # Construct NASA ground-truth labels.
        actual = np.zeros(len(test), dtype=int)

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        for start, end in intervals:

            if start < 0 or end >= len(test) or start > end:
                raise ValueError(
                    f"Invalid anomaly interval: {start}-{end}"
                )

            # Inclusive interval assumption, consistent with
            # our earlier P-1 evaluation.
            actual[start:end + 1] = 1

        metrics = calculate_metrics(actual, predicted)

        result = {
            "chan_id": channel,
            "spacecraft": spacecraft,
            "features": test.shape[1],
            "test_points": len(test),
            "actual_anomaly_points": int(actual.sum()),
            "predicted_points": int(predicted.sum()),
            "threshold": float(detection["final_threshold"]),
            "valid_mean_features": int(
                detection["valid_mean_features"].sum()
            ),
            "valid_std_features": int(
                detection["valid_std_features"].sum()
            ),
            **metrics,
        }

        results.append(result)

        print(
            f"Precision: {metrics['precision']:.4f} | "
            f"Recall: {metrics['recall']:.4f} | "
            f"F1: {metrics['f1']:.4f}"
        )

    except Exception as error:

        errors.append({
            "chan_id": channel,
            "error": str(error)
        })

        print("SKIPPED:", error)


# Save per-channel results.
results_df = pd.DataFrame(results)

OUTPUT_PATH.parent.mkdir(parents=True, exist_ok=True)
results_df.to_csv(OUTPUT_PATH, index=False)


# Overall micro metrics.
if len(results_df) > 0:

    total_tp = int(results_df["tp"].sum())
    total_fp = int(results_df["fp"].sum())
    total_fn = int(results_df["fn"].sum())
    total_tn = int(results_df["tn"].sum())

    micro = calculate_metrics_from_counts = {
        "precision": total_tp / (total_tp + total_fp)
        if total_tp + total_fp else 0.0,

        "recall": total_tp / (total_tp + total_fn)
        if total_tp + total_fn else 0.0,
    }

    p = micro["precision"]
    r = micro["recall"]

    micro["f1"] = (
        2 * p * r / (p + r)
        if p + r else 0.0
    )

    print("\n========== MULTIVARIATE EVALUATION ==========")

    print("Successfully evaluated:", len(results_df))
    print("Skipped channels:", len(errors))

    print("\nMicro metrics:")
    print("Precision:", round(micro["precision"], 4))
    print("Recall:", round(micro["recall"], 4))
    print("F1:", round(micro["f1"], 4))

    print("\nMacro metrics:")
    print(
        "Precision:",
        round(results_df["precision"].mean(), 4)
    )
    print(
        "Recall:",
        round(results_df["recall"].mean(), 4)
    )
    print(
        "F1:",
        round(results_df["f1"].mean(), 4)
    )

    print("\nMedian channel F1:",
          round(results_df["f1"].median(), 4))

    print("\nChannels with F1 >= 0.5:",
          int((results_df["f1"] >= 0.5).sum()))

    print("\nChannels with F1 = 0:",
          int((results_df["f1"] == 0).sum()))

    print("\nResults by spacecraft:")

    print(
        results_df.groupby("spacecraft")[
            ["precision", "recall", "f1"]
        ].mean().round(4)
    )

    print("\nTop 10 channels:")

    print(
        results_df.sort_values("f1", ascending=False)[
            ["chan_id", "spacecraft", "precision", "recall", "f1"]
        ].head(10).to_string(index=False)
    )

    print("\nBottom 10 channels:")

    print(
        results_df.sort_values("f1")[
            ["chan_id", "spacecraft", "precision", "recall", "f1"]
        ].head(10).to_string(index=False)
    )

print("\nSaved results to:", OUTPUT_PATH)

if errors:
    print("\n========== SKIPPED CHANNELS ==========")
    for item in errors:
        print(item["chan_id"], ":", item["error"])
