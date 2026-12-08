
import numpy as np

statistical = np.load(
    "experiments/p1_test_errors.npy"
)

level_shift = np.load(
    "experiments/p1_level_shift_test_scores.npy"
)

print("========== SCORE ALIGNMENT ==========")

print("Statistical shape:", statistical.shape)
print("Level shift shape:", level_shift.shape)

# Both should contain one score for each test
# position after their respective 30-step windows.
common_length = min(
    len(statistical),
    len(level_shift)
)

statistical = statistical[:common_length]
level_shift = level_shift[:common_length]

print("\nCommon length:", common_length)

print("\nStatistical score:")
print("Median:", np.median(statistical))
print("95th percentile:", np.percentile(statistical, 95))
print("99th percentile:", np.percentile(statistical, 99))

print("\nLevel-shift score:")
print("Median:", np.median(level_shift))
print("95th percentile:", np.percentile(level_shift, 95))
print("99th percentile:", np.percentile(level_shift, 99))

correlation = np.corrcoef(
    statistical,
    level_shift
)[0, 1]

print("\nPearson correlation:", correlation)

print("\n========== COMPLETE ==========")
