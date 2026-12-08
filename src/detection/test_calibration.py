
import numpy as np

from calibration import (
    calculate_thresholds,
    normalize_signals
)


# Artificial validation data:
# 100 timesteps, 3 features.

np.random.seed(42)

validation_signals = np.abs(
    np.random.normal(
        loc=0,
        scale=1,
        size=(100, 3)
    )
)

# Introduce a constant feature to test
# zero-threshold handling.
validation_signals[:, 2] = 0


# Step 1: Calculate thresholds.

thresholds, valid_features = calculate_thresholds(
    validation_signals,
    percentile=99
)

print("Validation shape:", validation_signals.shape)

print("\nThresholds:")
print(thresholds)

print("\nValid features:")
print(valid_features)


# Step 2: Create new observations.

test_signals = np.array([
    [0.5, 1.0, 0.2],
    [2.0, 3.0, 0.5],
    [4.0, 5.0, 1.0]
])


# Step 3: Normalize observations.

normalized, valid = normalize_signals(
    test_signals,
    thresholds
)

print("\nOriginal signals:")
print(test_signals)

print("\nNormalized signals:")
print(normalized)

print("\nFeatures usable for calibration:")
print(valid)
