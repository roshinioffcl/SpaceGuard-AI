
from pathlib import Path

import numpy as np
import pandas as pd

from src.detection.statistical_signals import (
    calculate_statistical_signals
)

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

RESULT_PATH = "experiments/hybrid_std_strategy_results.csv"

WINDOW_SIZE = 30
PERCENTILE = 95
MIN_CALIBRATION_POINTS = 10

results = pd.read_csv(RESULT_PATH)
fallback = results[results["detector"] == "all"]

print("========== EXACT CALIBRATION DIAGNOSTICS ==========")

for _, row in fallback.iterrows():

    channel = row["channel"]
    train_path = DATA_PATH / "train" / f"{channel}.npy"

    train = np.load(train_path)

    split_index = int(len(train) * 0.8)
    validation = train[split_index:]

    signals = calculate_statistical_signals(
        validation,
        window_size=WINDOW_SIZE
    )["std_change"]

    calibration_split = len(signals) // 2

    calibration = signals[:calibration_split]
    threshold_validation = signals[calibration_split:]

    thresholds = np.full(signals.shape[1], np.nan)

    for feature in range(signals.shape[1]):

        values = calibration[:, feature]
        values = values[np.isfinite(values)]

        if len(values) < MIN_CALIBRATION_POINTS:
            continue

        threshold = np.percentile(values, PERCENTILE)

        if threshold > 1e-12:
            thresholds[feature] = threshold

    valid_features = np.isfinite(thresholds)

    print(f"\nChannel: {channel}")
    print("Feature 0 calibration observations:",
          np.isfinite(calibration[:, 0]).sum())

    print("Feature 0 calibration standard deviation:",
          round(float(np.nanstd(calibration[:, 0])), 10))

    print("Feature 0 actual threshold:",
          thresholds[0])

    print("Feature 0 valid:", bool(valid_features[0]))

    print("Valid features:", int(valid_features.sum()))

    print("Valid feature indices:",
          np.where(valid_features)[0].tolist())

    print("Second-half Feature 0 signal percentiles:",
          np.nanpercentile(
              threshold_validation[:, 0],
              [50, 95, 99]
          ))

print("\n========== COMPLETE ==========")
