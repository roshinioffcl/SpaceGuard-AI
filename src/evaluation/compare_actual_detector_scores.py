
from pathlib import Path

import numpy as np

from src.detection.level_shift_detector import (
    calculate_level_shift_scores
)

from src.detection.statistical_detector import (
    detect_anomalies
)

DATA_PATH = (
    Path.home()
    / "Downloads"
    / "archive"
    / "data"
    / "data"
)

WINDOW_SIZE = 30

# Load P-1 telemetry.
train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

# Same chronological split used in our previous experiments.
split = int(len(train) * 0.8)

validation = train[split:]
reference = train[:split]

# Run the actual statistical detector.
statistical_result = detect_anomalies(
    validation_telemetry=validation,
    test_telemetry=test,
    window_size=WINDOW_SIZE,
    percentile=99
)

statistical_scores = np.asarray(
    statistical_result["anomaly_scores"],
    dtype=np.float64
)

# Run level-shift detector.
level_result = calculate_level_shift_scores(
    reference,
    test,
    window_size=WINDOW_SIZE
)

level_scores = np.max(
    level_result["scores"],
    axis=1
)

# Level-shift scores begin at original test index 29.
level_indices = np.arange(
    WINDOW_SIZE - 1,
    len(test)
)

# Statistical detector should return scores indexed
# by original test timestep.
if len(statistical_scores) != len(test):
    raise ValueError(
        "Unexpected statistical score shape: "
        f"{statistical_scores.shape}. "
        f"Expected {len(test)} scores."
    )

# Find test positions where both scores are valid.
valid_indices = np.flatnonzero(
    np.isfinite(statistical_scores)
)

common_indices = np.intersect1d(
    valid_indices,
    level_indices
)

if len(common_indices) == 0:
    raise ValueError("No common valid score positions.")

stat_common = statistical_scores[common_indices]

level_common = level_scores[
    common_indices - (WINDOW_SIZE - 1)
]

print("========== ACTUAL DETECTOR COMPARISON ==========")

print("\nArray shapes:")
print("Statistical:", statistical_scores.shape)
print("Level shift:", level_scores.shape)

print("\nAligned observations:", len(common_indices))
print(
    "First common test index:",
    common_indices[0]
)
print(
    "Last common test index:",
    common_indices[-1]
)

print("\nStatistical detector:")
print("Median:", np.median(stat_common))
print("95th percentile:", np.percentile(stat_common, 95))
print("99th percentile:", np.percentile(stat_common, 99))

print("\nLevel-shift detector:")
print("Median:", np.median(level_common))
print("95th percentile:", np.percentile(level_common, 95))
print("99th percentile:", np.percentile(level_common, 99))

print("\nPearson correlation:")
print(np.corrcoef(stat_common, level_common)[0, 1])

print("\n========== COMPLETE ==========")
