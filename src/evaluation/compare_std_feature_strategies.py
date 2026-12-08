
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import precision_score, recall_score, f1_score

from src.detection.statistical_signals import (
    calculate_statistical_signals
)


# --------------------------------------------------
# CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

WINDOW_SIZE = 30
PERCENTILE = 95

# Require enough validation observations for calibration.
MIN_VALIDATION_LENGTH = 4 * WINDOW_SIZE
MIN_CALIBRATION_POINTS = 10


# --------------------------------------------------
# LOAD ANNOTATIONS
# --------------------------------------------------

labels_df = pd.read_csv(LABEL_PATH)

# P-2 has conflicting duplicate annotation rows.
# Exclude it from this comparison.
labels_df = labels_df[
    labels_df["chan_id"] != "P-2"
].drop_duplicates(subset=["chan_id"])

print("\n========== CROSS-CHANNEL EXPERIMENT ==========")
print("Unique channels:", len(labels_df))
print("Percentile:", PERCENTILE)


# --------------------------------------------------
# CALIBRATE AND SCORE ONE DETECTOR
# --------------------------------------------------

def prepare_detector(validation_signals, test_signals, feature_mode):

    calibration_split = len(validation_signals) // 2

    calibration = validation_signals[:calibration_split]
    threshold_validation = validation_signals[calibration_split:]

    thresholds = np.full(
        validation_signals.shape[1],
        np.nan
    )

    for feature in range(validation_signals.shape[1]):

        values = calibration[:, feature]
        values = values[np.isfinite(values)]

        if len(values) < MIN_CALIBRATION_POINTS:
            continue

        threshold = np.percentile(values, PERCENTILE)

        if threshold > 1e-12:
            thresholds[feature] = threshold

    valid_features = np.isfinite(thresholds)

    if not np.any(valid_features):
        raise ValueError("No valid features for calibration.")

    # Feature 0 only, or every valid feature.
    if feature_mode == "feature0":

        if not valid_features[0]:
            raise ValueError("Feature 0 has no valid threshold.")

        selected_features = np.zeros(
            len(thresholds),
            dtype=bool
        )
        selected_features[0] = True

    elif feature_mode == "all":

        selected_features = valid_features

    else:
        raise ValueError("Unknown feature mode.")

    # Normalize using thresholds from calibration data.
    normalized_validation = (
        threshold_validation[:, selected_features] /
        thresholds[selected_features]
    )

    normalized_test = (
        test_signals[:, selected_features] /
        thresholds[selected_features]
    )

    # Maximum normalized feature score.
    validation_scores = np.max(
        normalized_validation,
        axis=1
    )

    test_scores = np.max(
        normalized_test,
        axis=1
    )

    # Final threshold from the second half of validation.
    final_threshold = np.percentile(
        validation_scores,
        PERCENTILE
    )

    return test_scores, final_threshold



# --------------------------------------------------
# EVALUATE ALL CHANNELS
# Each detector is evaluated independently.
# Failure of Feature 0 must not skip the all-feature
# detector for that channel.
# --------------------------------------------------

channel_results = []
skipped = []

for _, row in labels_df.iterrows():

    channel = row["chan_id"]

    try:
        train_path = DATA_PATH / "train" / f"{channel}.npy"
        test_path = DATA_PATH / "test" / f"{channel}.npy"

        if not train_path.exists() or not test_path.exists():
            raise ValueError("Missing train or test file.")

        train = np.load(train_path)
        test = np.load(test_path)

        if train.ndim != 2 or test.ndim != 2:
            raise ValueError("Invalid telemetry dimensions.")

        if train.shape[1] != test.shape[1]:
            raise ValueError("Feature count mismatch.")

        split_index = int(len(train) * 0.8)
        validation = train[split_index:]

        if len(validation) < MIN_VALIDATION_LENGTH:
            raise ValueError("Insufficient validation length.")

        if not np.isfinite(validation).all():
            raise ValueError("Non-finite validation values.")

        if not np.isfinite(test).all():
            raise ValueError("Non-finite test values.")

        val_signals = calculate_statistical_signals(
            validation,
            window_size=WINDOW_SIZE
        )

        test_signals = calculate_statistical_signals(
            test,
            window_size=WINDOW_SIZE
        )

        val_std = val_signals["std_change"]
        test_std = test_signals["std_change"]

        common_start = 2 * WINDOW_SIZE - 1

        intervals = ast.literal_eval(
            row["anomaly_sequences"]
        )

        ground_truth = np.zeros(len(test), dtype=bool)

        for start, end in intervals:

            if start < 0 or end >= len(test) or start > end:
                raise ValueError("Invalid anomaly interval.")

            ground_truth[start:end + 1] = True

        y_true = ground_truth[common_start:]

        if len(y_true) == 0 or not np.any(y_true):
            raise ValueError("No labelled observations.")

        # Evaluate each strategy independently.
        for mode in ["feature0", "all"]:

            try:
                scores, threshold = prepare_detector(
                    val_std,
                    test_std,
                    mode
                )

                scores = scores[common_start:]

                if len(scores) != len(y_true):
                    raise ValueError("Score and label lengths differ.")

                if not np.isfinite(scores).all():
                    raise ValueError("Non-finite anomaly scores.")

                predictions = scores > threshold

                tp = int(np.sum(predictions & y_true))
                fp = int(np.sum(predictions & ~y_true))
                fn = int(np.sum(~predictions & y_true))
                tn = int(np.sum(~predictions & ~y_true))

                precision = precision_score(
                    y_true, predictions, zero_division=0
                )

                recall = recall_score(
                    y_true, predictions, zero_division=0
                )

                f1 = f1_score(
                    y_true, predictions, zero_division=0
                )

                channel_results.append({
                    "channel": channel,
                    "spacecraft": row["spacecraft"],
                    "detector": mode,
                    "anomaly_points": int(y_true.sum()),
                    "precision": precision,
                    "recall": recall,
                    "f1": f1,
                    "TP": tp,
                    "FP": fp,
                    "FN": fn,
                    "TN": tn,
                    "alerts": int(predictions.sum())
                })

                print(f"Evaluated: {channel} - {mode}")

            except Exception as error:

                skipped.append({
                    "channel": channel,
                    "detector": mode,
                    "reason": str(error)
                })

                print(
                    f"Skipped: {channel} - {mode} - {error}"
                )

    except Exception as error:

        for mode in ["feature0", "all"]:

            skipped.append({
                "channel": channel,
                "detector": mode,
                "reason": str(error)
            })

        print(f"Skipped channel: {channel} - {error}")


# --------------------------------------------------
# SUMMARIZE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(channel_results)

if results_df.empty:
    raise RuntimeError("No channels were successfully evaluated.")



# --------------------------------------------------
# SUMMARIZE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(channel_results)

if results_df.empty:
    raise RuntimeError("No channels were successfully evaluated.")


print("\n========== CHANNEL SUMMARY ==========")
print("Successfully evaluated:", results_df["channel"].nunique())
print("Skipped:", len(skipped))


for mode in ["feature0", "all"]:

    subset = results_df[
        results_df["detector"] == mode
    ]

    tp = subset["TP"].sum()
    fp = subset["FP"].sum()
    fn = subset["FN"].sum()
    tn = subset["TN"].sum()

    micro_precision = tp / (tp + fp) if tp + fp else 0
    micro_recall = tp / (tp + fn) if tp + fn else 0

    micro_f1 = (
        2 * micro_precision * micro_recall /
        (micro_precision + micro_recall)
        if micro_precision + micro_recall else 0
    )

    print(f"\n========== {mode.upper()} DETECTOR ==========")

    print("Micro precision:", round(micro_precision, 4))
    print("Micro recall:", round(micro_recall, 4))
    print("Micro F1:", round(micro_f1, 4))

    print("Macro precision:", round(subset["precision"].mean(), 4))
    print("Macro recall:", round(subset["recall"].mean(), 4))
    print("Macro F1:", round(subset["f1"].mean(), 4))

    print("Median channel F1:", round(subset["f1"].median(), 4))
    print("Channels with F1 >= 0.5:", int((subset["f1"] >= 0.5).sum()))
    print("Channels with F1 = 0:", int((subset["f1"] == 0).sum()))

    print("Total TP:", int(tp))
    print("Total FP:", int(fp))
    print("Total FN:", int(fn))
    print("Total TN:", int(tn))


# --------------------------------------------------
# SAVE RESULTS
# --------------------------------------------------

output_path = Path(
    "experiments/std_feature_strategy_comparison.csv"
)

results_df.to_csv(output_path, index=False)

if skipped:
    pd.DataFrame(skipped).to_csv(
        "experiments/std_feature_strategy_skipped.csv",
        index=False
    )

print("\nSaved:", output_path)

if skipped:
    print("Skipped-channel details saved.")
