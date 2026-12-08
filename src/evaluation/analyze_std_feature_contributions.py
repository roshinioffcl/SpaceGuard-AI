
import ast
import numpy as np
import pandas as pd

from pathlib import Path

from sklearn.metrics import (
    roc_auc_score,
    average_precision_score,
    precision_score,
    recall_score,
    f1_score
)

from src.detection.statistical_signals import (
    calculate_statistical_signals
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

validation_signals = calculate_statistical_signals(
    validation,
    window_size=WINDOW_SIZE
)

test_signals = calculate_statistical_signals(
    test,
    window_size=WINDOW_SIZE
)

val_std = validation_signals["std_change"]
test_std = test_signals["std_change"]


# --------------------------------------------------
# 3. CALIBRATION SPLIT
# --------------------------------------------------

calibration_split = len(validation) // 2

calibration_data = val_std[:calibration_split]
threshold_data = val_std[calibration_split:]


# --------------------------------------------------
# 4. CALIBRATE EACH FEATURE
# --------------------------------------------------

feature_thresholds = np.nanpercentile(
    calibration_data,
    PERCENTILE,
    axis=0
)

valid_features = (
    np.isfinite(feature_thresholds) &
    (feature_thresholds > 1e-12)
)

normalized_validation = np.full_like(
    val_std,
    np.nan
)

normalized_test = np.full_like(
    test_std,
    np.nan
)

normalized_validation[:, valid_features] = (
    val_std[:, valid_features] /
    feature_thresholds[valid_features]
)

normalized_test[:, valid_features] = (
    test_std[:, valid_features] /
    feature_thresholds[valid_features]
)

print("\n========== FEATURE CONFIGURATION ==========")

print("Total features:", train.shape[1])
print("Valid features:", int(valid_features.sum()))

# --------------------------------------------------
# 5. LOAD NASA LABELS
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


# First valid statistical comparison is index 59.
COMMON_START = 2 * WINDOW_SIZE - 1

y_true = ground_truth[COMMON_START:]

test_scores = normalized_test[COMMON_START:]


# --------------------------------------------------
# 6. FEATURE-BY-FEATURE ANALYSIS
# --------------------------------------------------

results = []

for feature in range(train.shape[1]):

    if not valid_features[feature]:
        continue

    scores = test_scores[:, feature]

    valid = np.isfinite(scores)

    scores = scores[valid]
    actual = y_true[valid]

    # Independent feature threshold calibrated on
    # the second half of validation data.
    validation_feature_scores = normalized_validation[
        calibration_split:, feature
    ]

    validation_feature_scores = (
        validation_feature_scores[
            np.isfinite(validation_feature_scores)
        ]
    )

    if len(validation_feature_scores) == 0:
        continue

    threshold = np.percentile(
        validation_feature_scores,
        PERCENTILE
    )

    predictions = scores > threshold

    anomaly_scores = scores[actual]
    other_scores = scores[~actual]

    results.append({
        "feature": feature,
        "threshold": threshold,
        "anomaly_mean": np.mean(anomaly_scores),
        "other_mean": np.mean(other_scores),
        "score_ratio": (
            np.mean(anomaly_scores) /
            (np.mean(other_scores) + 1e-12)
        ),
        "roc_auc": roc_auc_score(actual, scores),
        "average_precision": average_precision_score(
            actual, scores
        ),
        "precision": precision_score(
            actual, predictions, zero_division=0
        ),
        "recall": recall_score(
            actual, predictions, zero_division=0
        ),
        "f1": f1_score(
            actual, predictions, zero_division=0
        ),
        "alerts": int(predictions.sum())
    })


results_df = pd.DataFrame(results)

results_df = results_df.sort_values(
    "average_precision",
    ascending=False
)


# --------------------------------------------------
# 7. DOMINANT FEATURE ANALYSIS
# --------------------------------------------------

# Find which feature has the largest normalized
# standard-deviation score at each test observation.

safe_scores = np.where(
    np.isfinite(test_scores),
    test_scores,
    -np.inf
)

dominant_features = np.argmax(
    safe_scores,
    axis=1
)

all_invalid = ~np.any(
    np.isfinite(test_scores),
    axis=1
)

# Use the same overall threshold as the std-only
# ablation experiment.
overall_threshold = np.percentile(
    normalized_validation[
        calibration_split:
    ][:, valid_features].max(axis=1),
    PERCENTILE
)

overall_alerts = (
    np.max(safe_scores, axis=1) > overall_threshold
) & ~all_invalid

dominant_alerts = dominant_features[overall_alerts]

dominant_counts = pd.Series(
    dominant_alerts
).value_counts().sort_values(ascending=False)


# --------------------------------------------------
# 8. DISPLAY RESULTS
# --------------------------------------------------

print("\n========== FEATURE PERFORMANCE ==========")

print(
    results_df.to_string(
        index=False,
        float_format=lambda x: f"{x:.5f}"
    )
)

print("\n========== DOMINANT FEATURES IN STD ALERTS ==========")

print("Total standard-deviation alerts:", int(overall_alerts.sum()))

for feature, count in dominant_counts.items():

    percentage = count / max(overall_alerts.sum(), 1) * 100

    print(
        f"Feature {feature}: {count} alerts "
        f"({percentage:.2f}%)"
    )


# --------------------------------------------------
# 9. SAVE RESULTS
# --------------------------------------------------

output_path = Path(
    "experiments/p1_std_feature_contributions.csv"
)

results_df.to_csv(
    output_path,
    index=False
)

print("\nSaved:", output_path)
