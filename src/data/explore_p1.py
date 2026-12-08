
import ast
import pandas as pd
import numpy as np
import matplotlib.pyplot as plt

# 1. Load the labels
labels = pd.read_csv("data/external/labeled_anomalies.csv")

# 2. Select P-1 metadata
row = labels[labels["chan_id"] == "P-1"].iloc[0]

# 3. Load the P-1 test telemetry
test_path = r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
data = np.load(test_path)

# 4. Parse the anomaly intervals
anomaly_intervals = ast.literal_eval(row["anomaly_sequences"])

print("Channel:", row["chan_id"])
print("Spacecraft:", row["spacecraft"])
print("Test shape:", data.shape)
print("Anomaly intervals:", anomaly_intervals)

# 5. Plot the first feature
signal = data[:, 0]
print("\n--- ANOMALY REGION ANALYSIS ---")

for start, end in anomaly_intervals:
    region = signal[start:end + 1]

    print(f"\nInterval: {start} to {end}")
    print("Minimum:", np.min(region))
    print("Maximum:", np.max(region))
    print("Mean:", np.mean(region))
    print("Standard deviation:", np.std(region))
# Compare normal telemetry against labelled anomaly regions

normal_mask = np.ones(len(signal), dtype=bool)

for start, end in anomaly_intervals:
    normal_mask[start:end + 1] = False

normal_signal = signal[normal_mask]

print("\n--- NORMAL TELEMETRY BASELINE ---")
print("Minimum:", np.min(normal_signal))
print("Maximum:", np.max(normal_signal))
print("Mean:", np.mean(normal_signal))
print("Standard deviation:", np.std(normal_signal))
print("\n--- FEATURE ANALYSIS TEST ---")
print("Number of features:", data.shape[1])
plt.figure(figsize=(15, 5))
plt.plot(signal, linewidth=0.7, label="Telemetry signal")

# 6. Highlight known anomaly intervals
for start, end in anomaly_intervals:
    plt.axvspan(
        start,
        end,
        color="red",
        alpha=0.2
    )

plt.title("SpaceGuard AI - P-1 Telemetry with Labeled Anomalies")
plt.xlabel("Time-step index")
plt.ylabel("Normalized telemetry value")
plt.legend()
plt.grid(alpha=0.2)
plt.tight_layout()

plt.savefig("experiments/p1_telemetry.png", dpi=150)
plt.show()
# 7. Create a mask for normal telemetry points
normal_mask = np.ones(len(signal), dtype=bool)

for start, end in anomaly_intervals:
    normal_mask[start:end + 1] = False

# 8. Extract normal telemetry
normal_signal = signal[normal_mask]

print("\n--- NORMAL TELEMETRY BASELINE ---")
print("Minimum:", np.min(normal_signal))
print("Maximum:", np.max(normal_signal))
print("Mean:", np.mean(normal_signal))
print("Standard deviation:", np.std(normal_signal))

# 9. Compare anomaly regions against normal behaviour
print("\n--- ANOMALY VS NORMAL COMPARISON ---")

for start, end in anomaly_intervals:
    region = signal[start:end + 1]

    print(f"\nInterval: {start} to {end}")
    print("Anomaly mean:", np.mean(region))
    print("Normal mean:", np.mean(normal_signal))
    print("Anomaly std:", np.std(region))
    print("Normal std:", np.std(normal_signal))
# 10. Compare all 25 features

anomaly_data = data[~normal_mask]

normal_mean = np.mean(data[normal_mask], axis=0)
anomaly_mean = np.mean(anomaly_data, axis=0)

normal_std = np.std(data[normal_mask], axis=0)
anomaly_std = np.std(anomaly_data, axis=0)

# Measure how much each feature's mean changes
mean_shift = np.abs(anomaly_mean - normal_mean)

# Compare mean changes relative to normal variation
normalized_shift = np.divide(
    mean_shift,
    normal_std,
    out=np.full_like(mean_shift, np.nan),
    where=normal_std > 1e-8
)

# Compare standard deviations
std_ratio = np.divide(
    anomaly_std,
    normal_std,
    out=np.full_like(anomaly_std, np.nan),
    where=normal_std > 1e-8
)

feature_analysis = pd.DataFrame({
    "Feature": range(data.shape[1]),
    "Normal Mean": normal_mean,
    "Anomaly Mean": anomaly_mean,
    "Normal Std": normal_std,
    "Anomaly Std": anomaly_std,
    "Mean Shift": mean_shift,
    "Normalized Shift": normalized_shift,
    "Std Ratio": std_ratio
})

feature_analysis = feature_analysis.sort_values(
    by="Normalized Shift",
    ascending=False,
    na_position="last"
)

print("\n--- ALL FEATURE COMPARISON ---")
print(feature_analysis.to_string(index=False))
# 11. Compare selected features in each anomaly interval

selected_features = [0, 12, 8]

print("\n--- INDIVIDUAL ANOMALY FEATURE ANALYSIS ---")

for start, end in anomaly_intervals:

    region = data[start:end + 1]

    print(f"\nAnomaly interval: {start} to {end}")

    for feature in selected_features:

        anomaly_values = region[:, feature]
        baseline_values = data[normal_mask, feature]

        print(f"\nFeature {feature}")
        print("Unlabelled mean:", np.mean(baseline_values))
        print("Interval mean:", np.mean(anomaly_values))
        print("Unlabelled std:", np.std(baseline_values))
        print("Interval std:", np.std(anomaly_values))
# 12. Investigate sparse feature behaviour

print("\n--- FEATURE VALUE INVESTIGATION ---")

for feature in [8, 12]:

    values = data[:, feature]

    print(f"\nFEATURE {feature}")

    print("Total values:", len(values))
    print("Non-zero values:", np.count_nonzero(values))
    print("Zero values:", np.sum(values == 0))
    print("Unique values:", len(np.unique(values)))

    print("Most common values:")
    unique, counts = np.unique(values, return_counts=True)

    order = np.argsort(counts)[::-1]

    for i in order[:10]:
        print(f"Value: {unique[i]:.6f}, Count: {counts[i]}")
# 13. Check sparse feature positions

feature_8 = data[:, 8]
feature_12 = data[:, 12]

indices_8 = np.where(feature_8 != 0)[0]
indices_12 = np.where(feature_12 != 0)[0]

print("\n--- SPARSE FEATURE POSITION ANALYSIS ---")

print("Feature 8 non-zero positions:", indices_8)
print("Feature 12 non-zero positions:", indices_12)

print(
    "Are both features identical?",
    np.array_equal(feature_8, feature_12)
)

print(
    "Do they share the same non-zero positions?",
    np.array_equal(indices_8, indices_12)
)
# 14. Inspect telemetry around sparse feature events

print("\n--- SPARSE EVENT CONTEXT ---")

event_positions = sorted(
    set(indices_8).union(set(indices_12))
)

for position in event_positions:

    start = max(0, position - 3)
    end = min(len(data), position + 4)

    print(f"\nEvent at timestep: {position}")
    print("Inside labelled anomaly:", any(
        a <= position <= b
        for a, b in anomaly_intervals
    ))

    print("Timestep | Feature 0 | Feature 8 | Feature 12")

    for i in range(start, end):
        print(
            f"{i:8d} | "
            f"{data[i, 0]:9.4f} | "
            f"{data[i, 8]:9.1f} | "
            f"{data[i, 12]:10.1f}"
        )