
from pathlib import Path
from collections import Counter
import ast

import numpy as np
import pandas as pd


# Dataset locations
DATASET_DIR = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TRAIN_DIR = DATASET_DIR / "train"
TEST_DIR = DATASET_DIR / "test"

LABELS_PATH = Path("data/external/labeled_anomalies.csv")


# Load metadata
labels = pd.read_csv(LABELS_PATH)

# Validation results
missing_train = []
missing_test = []
shape_errors = []
length_mismatches = []
invalid_intervals = []
non_finite_values = []

feature_counts = Counter()
validated_channels = 0


# Validate each channel
for _, row in labels.iterrows():

    channel = row["chan_id"]

    train_path = TRAIN_DIR / f"{channel}.npy"
    test_path = TEST_DIR / f"{channel}.npy"

    if not train_path.exists():
        missing_train.append(channel)
        continue

    if not test_path.exists():
        missing_test.append(channel)
        continue

    train_data = np.load(train_path)
    test_data = np.load(test_path)

    # Check dimensions
    if train_data.ndim != 2 or test_data.ndim != 2:
        shape_errors.append(channel)
        continue

    # Check that train and test have matching feature counts
    if train_data.shape[1] != test_data.shape[1]:
        shape_errors.append(
            (channel, train_data.shape, test_data.shape)
        )
        continue

    # Record the number of features
    feature_counts[train_data.shape[1]] += 1

    # Check sequence length against metadata
    expected_length = int(row["num_values"])
    actual_length = len(test_data)

    if actual_length != expected_length:
        length_mismatches.append(
            (channel, expected_length, actual_length)
        )

    # Check for NaN and infinity
    if not np.isfinite(train_data).all():
        non_finite_values.append(f"{channel} (train)")

    if not np.isfinite(test_data).all():
        non_finite_values.append(f"{channel} (test)")

    # Check anomaly interval boundaries
    intervals = ast.literal_eval(row["anomaly_sequences"])

    for start, end in intervals:

        if (
            start < 0
            or end < start
            or end >= actual_length
        ):
            invalid_intervals.append(
                (channel, start, end, actual_length)
            )

    validated_channels += 1


# Display results
print("\n========== DATASET VALIDATION ==========")

print("Total channels:", len(labels))
print("Validated channels:", validated_channels)

print("\nFeature configurations:")
for features, count in sorted(feature_counts.items()):
    print(f"{features} features: {count} channels")

print("\nMissing training files:", missing_train)
print("Missing test files:", missing_test)
print("Shape errors:", shape_errors)
print("Length mismatches:", length_mismatches)
print("Invalid anomaly intervals:", invalid_intervals)
print("Non-finite values:", non_finite_values)


# Final result
all_checks_passed = all([
    validated_channels == len(labels),
    not missing_train,
    not missing_test,
    not shape_errors,
    not length_mismatches,
    not invalid_intervals,
    not non_finite_values,
])

print("\n========== FINAL RESULT ==========")

if all_checks_passed:
    print("All dataset validation checks passed!")
else:
    print("Some validation checks need investigation.")
