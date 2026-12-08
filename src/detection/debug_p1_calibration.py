
import numpy as np

from statistical_signals import calculate_statistical_signals
from calibration import calculate_thresholds, normalize_signals
from feature_contributions import analyze_feature_contributions


DATA_PATH = r"C:\Users\roshi\Downloads\archive\data\data"

train_data = np.load(DATA_PATH + r"\train\P-1.npy")

# Same validation split used by our detector.
split_index = int(len(train_data) * 0.8)
validation_data = train_data[split_index:]

print("Validation shape:", validation_data.shape)

# Calculate statistical signals.
signals = calculate_statistical_signals(
    validation_data,
    window_size=30
)

mean_signals = signals["mean_change"]
std_signals = signals["std_change"]

# Divide validation into calibration and scoring portions.
calibration_split = len(validation_data) // 2

calibration_mean = mean_signals[:calibration_split]
calibration_std = std_signals[:calibration_split]

scoring_mean = mean_signals[calibration_split:]
scoring_std = std_signals[calibration_split:]

# Calculate thresholds from the first half.
mean_thresholds, valid_mean = calculate_thresholds(
    calibration_mean,
    percentile=99
)

std_thresholds, valid_std = calculate_thresholds(
    calibration_std,
    percentile=99
)

print("\n========== THRESHOLD DIAGNOSTICS ==========")

print("Mean thresholds:")
print(mean_thresholds)

print("Std thresholds:")
print(std_thresholds)

print("\nValid mean features:", np.sum(valid_mean))
print("Valid std features:", np.sum(valid_std))

print("\nMean threshold values by feature:")
for i, value in enumerate(mean_thresholds):
    print(f"Feature {i}: {value}")

print("\nStd threshold values by feature:")
for i, value in enumerate(std_thresholds):
    print(f"Feature {i}: {value}")

# Normalize the complete validation signals.
normalized_mean, _ = normalize_signals(
    mean_signals,
    mean_thresholds
)

normalized_std, _ = normalize_signals(
    std_signals,
    std_thresholds
)

# Calculate combined anomaly scores.

contributions = analyze_feature_contributions(
    normalized_mean,
    normalized_std
)

print("\n========== SCORE GENERATION DEBUG ==========")

feature_scores = contributions["feature_scores"]
validation_scores = contributions["anomaly_scores"]

print("Normalized mean finite values:",
      np.isfinite(normalized_mean).sum())

print("Normalized std finite values:",
      np.isfinite(normalized_std).sum())

print("Feature score shape:", feature_scores.shape)

print("Finite feature scores:",
      np.isfinite(feature_scores).sum())

print("Finite combined scores:",
      np.isfinite(validation_scores).sum())

print("Finite combined scores in second half:",
      np.isfinite(validation_scores[calibration_split:]).sum())

print("\nFirst 10 combined scores:")
print(validation_scores[:10])

print("\nCombined scores around calibration split:")
print(validation_scores[280:300])

print("\nFirst 10 feature scores:")
print(feature_scores[:10])


# Inspect the second half, which calibrates the final threshold.
final_scores = validation_scores[calibration_split:]
finite_scores = final_scores[np.isfinite(final_scores)]

print("\n========== FINAL SCORE DIAGNOSTICS ==========")

print("Total scoring observations:", len(final_scores))
print("Finite scoring observations:", len(finite_scores))
print("Invalid scoring observations:",
      np.sum(~np.isfinite(final_scores)))

if len(finite_scores) > 0:
    print("Minimum score:", np.min(finite_scores))
    print("Maximum score:", np.max(finite_scores))
    print("99th percentile:",
          np.percentile(finite_scores, 99))
else:
    print("No finite scores available!")

# Check individual feature signals.
print("\n========== FEATURE AVAILABILITY ==========")

for i in range(validation_data.shape[1]):
    mean_valid = np.sum(np.isfinite(normalized_mean[:, i]))
    std_valid = np.sum(np.isfinite(normalized_std[:, i]))

    print(
        f"Feature {i}: "
        f"mean valid={mean_valid}, "
        f"std valid={std_valid}"
    )
