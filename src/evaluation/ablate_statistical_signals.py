
import ast
import numpy as np
import pandas as pd

from pathlib import Path
from sklearn.metrics import (
    precision_score,
    recall_score,
    f1_score,
    roc_auc_score,
    average_precision_score,
    confusion_matrix
)

from src.detection.statistical_signals import (
    calculate_statistical_signals
)

from src.detection.calibration import (
    calculate_thresholds,
    normalize_signals
)


# --------------------------------------------------
# 1. CONFIGURATION
# --------------------------------------------------

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

LABEL_PATH = Path("data/external/labeled_anomalies.csv")

WINDOW_SIZE = 30
PERCENTILE = 99


# --------------------------------------------------
# 2. LOAD DATA
# --------------------------------------------------

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

split_index = int(len(train) * 0.8)

validation = train[split_index:]

print("\n========== DATA INFORMATION ==========")
print("Validation:", validation.shape)
print("Test:", test.shape)


# --------------------------------------------------
# 3. CALCULATE STATISTICAL SIGNALS
# --------------------------------------------------

validation_signals = calculate_statistical_signals(
    validation,
    window_size=WINDOW_SIZE
)

test_signals = calculate_statistical_signals(
    test,
    window_size=WINDOW_SIZE
)

val_mean = validation_signals["mean_change"]
val_std = validation_signals["std_change"]

test_mean = test_signals["mean_change"]
test_std = test_signals["std_change"]


# --------------------------------------------------
# 4. SPLIT VALIDATION FOR CALIBRATION
# --------------------------------------------------

calibration_split = len(validation) // 2

val_cal_mean = val_mean[:calibration_split]
val_cal_std = val_std[:calibration_split]

print("\nCalibration observations:", calibration_split)
print("Threshold-selection observations:",
      len(validation) - calibration_split)


# --------------------------------------------------
# 5. CALIBRATE EACH FEATURE
# --------------------------------------------------

mean_thresholds, valid_mean = calculate_thresholds(
    val_cal_mean,
    percentile=PERCENTILE
)

std_thresholds, valid_std = calculate_thresholds(
    val_cal_std,
    percentile=PERCENTILE
)

print("\nValid mean-change features:", int(valid_mean.sum()))
print("Valid std-change features:", int(valid_std.sum()))


# --------------------------------------------------
# 6. NORMALIZE SIGNALS
# --------------------------------------------------

normalized_val_mean, _ = normalize_signals(
    val_mean,
    mean_thresholds
)

normalized_val_std, _ = normalize_signals(
    val_std,
    std_thresholds
)

normalized_test_mean, _ = normalize_signals(
    test_mean,
    mean_thresholds
)

normalized_test_std, _ = normalize_signals(
    test_std,
    std_thresholds
)


# --------------------------------------------------
# 7. CALCULATE ANOMALY SCORES
# --------------------------------------------------

def maximum_valid_score(scores):

    scores = np.asarray(scores, dtype=np.float64)

    valid = np.isfinite(scores)

    safe_scores = np.where(
        valid,
        scores,
        -np.inf
    )

    result = np.max(safe_scores, axis=1)

    result[~np.any(valid, axis=1)] = np.nan

    return result


# Mean-only scores
val_mean_scores = maximum_valid_score(
    normalized_val_mean
)

test_mean_scores = maximum_valid_score(
    normalized_test_mean
)


# Standard-deviation-only scores
val_std_scores = maximum_valid_score(
    normalized_val_std
)

test_std_scores = maximum_valid_score(
    normalized_test_std
)


# Combined scores
val_combined_scores = maximum_valid_score(
    np.concatenate(
        [normalized_val_mean, normalized_val_std],
        axis=1
    )
)

test_combined_scores = maximum_valid_score(
    np.concatenate(
        [normalized_test_mean, normalized_test_std],
        axis=1
    )
)


# --------------------------------------------------
# 8. CALIBRATE FINAL THRESHOLDS
# --------------------------------------------------

def calibrate_final_threshold(scores):

    threshold_scores = scores[calibration_split:]

    valid_scores = threshold_scores[
        np.isfinite(threshold_scores)
    ]

    if len(valid_scores) == 0:
        raise ValueError("No valid calibration scores.")

    return np.percentile(
        valid_scores,
        PERCENTILE
    )


threshold_mean = calibrate_final_threshold(
    val_mean_scores
)

threshold_std = calibrate_final_threshold(
    val_std_scores
)

threshold_combined = calibrate_final_threshold(
    val_combined_scores
)


# --------------------------------------------------
# 9. LOAD GROUND-TRUTH LABELS
# --------------------------------------------------

labels_df = pd.read_csv(LABEL_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

ground_truth = np.zeros(
    len(test),
    dtype=bool
)

for start, end in intervals:
    ground_truth[start:end + 1] = True


# First valid statistical comparison is at index 59.
COMMON_START = 2 * WINDOW_SIZE - 1

y_true = ground_truth[COMMON_START:]


# --------------------------------------------------
# 10. EVALUATION
# --------------------------------------------------

def evaluate(name, scores, threshold):

    predictions = scores > threshold

    # Ignore invalid statistical observations.
    valid = np.isfinite(scores)

    actual = y_true[valid]
    predicted = predictions[valid]
    valid_scores = scores[valid]

    tn, fp, fn, tp = confusion_matrix(
        actual,
        predicted,
        labels=[False, True]
    ).ravel()

    result = {
        "detector": name,
        "threshold": threshold,
        "precision": precision_score(
            actual, predicted, zero_division=0
        ),
        "recall": recall_score(
            actual, predicted, zero_division=0
        ),
        "f1": f1_score(
            actual, predicted, zero_division=0
        ),
        "roc_auc": roc_auc_score(
            actual, valid_scores
        ),
        "average_precision": average_precision_score(
            actual, valid_scores
        ),
        "TP": tp,
        "FP": fp,
        "TN": tn,
        "FN": fn,
        "alerts": int(predicted.sum())
    }

    print(f"\n{name}")
    print("-" * 55)

    for key, value in result.items():

        if key == "detector":
            continue

        if isinstance(value, (float, np.floating)):
            print(f"{key}: {value:.5f}")
        else:
            print(f"{key}: {value}")

    return result


print("\n========== STATISTICAL SIGNAL ABLATION ==========")

print("Evaluation observations:", len(y_true))
print("Labelled observations:", int(y_true.sum()))

results = []

results.append(
    evaluate(
        "MEAN CHANGE ONLY",
        test_mean_scores[COMMON_START:],
        threshold_mean
    )
)

results.append(
    evaluate(
        "STD CHANGE ONLY",
        test_std_scores[COMMON_START:],
        threshold_std
    )
)

results.append(
    evaluate(
        "COMBINED",
        test_combined_scores[COMMON_START:],
        threshold_combined
    )
)


# --------------------------------------------------
# 11. SAVE RESULTS
# --------------------------------------------------

results_df = pd.DataFrame(results)

output_path = Path(
    "experiments/p1_statistical_ablation.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\n========== FINAL COMPARISON ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\nSaved:", output_path)
