
import numpy as np

from statistical_detector import detect_anomalies


np.random.seed(42)

# Simulated validation telemetry.
# 300 timesteps, 4 features.
validation_telemetry = np.random.normal(
    loc=0,
    scale=1,
    size=(300, 4)
)

# Simulated test telemetry.
test_telemetry = np.random.normal(
    loc=0,
    scale=1,
    size=(300, 4)
)

# Introduce an artificial anomaly:
# Feature 1 experiences a level shift.
test_telemetry[150:220, 1] += 6

# Feature 2 experiences increased variability.
test_telemetry[150:220, 2] *= 4


results = detect_anomalies(
    validation_telemetry=validation_telemetry,
    test_telemetry=test_telemetry,
    window_size=30,
    percentile=99
)


print("Test telemetry shape:")
print(test_telemetry.shape)

print("\nAnomaly score shape:")
print(results["anomaly_scores"].shape)

print("\nCalibration thresholds:")
print("Mean:", results["mean_thresholds"])
print("Std:", results["std_thresholds"])

print("\nValid features:")
print("Mean:", results["valid_mean_features"])
print("Std:", results["valid_std_features"])

print("\nTotal detected points:")
print(np.sum(results["anomaly_flags"]))

print("\nHighest anomaly score:")
max_index = np.nanargmax(results["anomaly_scores"])

print("Timestep:", max_index)
print("Score:", results["anomaly_scores"][max_index])
print("Dominant feature:", results["dominant_features"][max_index])
print("Dominant signal:", results["dominant_signals"][max_index])
print("Contributing features:", results["contributing_features"][max_index])

# Inspect alert locations.

alert_indices = np.where(
    results["anomaly_flags"]
)[0]

print("\nFirst 30 alert locations:")
print(alert_indices[:30])

# Group consecutive alert points into ranges.
if len(alert_indices) > 0:
    ranges = []

    start = previous = alert_indices[0]

    for index in alert_indices[1:]:
        if index == previous + 1:
            previous = index
        else:
            ranges.append((start, previous))
            start = previous = index

    ranges.append((start, previous))

    print("\nDetected alert ranges:")

    for start, end in ranges:
        print(
            f"{start} - {end} "
            f"({end - start + 1} points)"
        )

# Count detections around the artificial event.
print("\nDetection counts:")
print(
    "Before event (59-149):",
    np.sum(results["anomaly_flags"][59:150])
)
print(
    "During event (150-219):",
    np.sum(results["anomaly_flags"][150:220])
)
print(
    "After event (220-299):",
    np.sum(results["anomaly_flags"][220:300])
)
# Investigate which signals generate alerts.

mean_scores = results["normalized_mean_change"]
std_scores = results["normalized_std_change"]

print("\nSignal investigation:")

for name, signals in [
    ("Mean change", mean_scores),
    ("Std change", std_scores)
]:
    print(f"\n{name}")

    print(
        "Before event:",
        np.sum(signals[59:150] > 1)
    )

    print(
        "During event:",
        np.sum(signals[150:220] > 1)
    )

    print(
        "After event:",
        np.sum(signals[220:300] > 1)
    )
    print("\nFinal combined alert threshold:")
    print(results["final_threshold"])

print("\nFINAL ALERT THRESHOLD:")
print(results["final_threshold"])

print("\nSCORE DISTRIBUTION BY PERIOD:")

periods = {
    "Before event": (59, 150),
    "During event": (150, 220),
    "After event": (220, 300)
}

for name, (start, end) in periods.items():

    scores = results["anomaly_scores"][start:end]
    valid_scores = scores[np.isfinite(scores)]

    alerts = results["anomaly_flags"][start:end]

    print(f"\n{name}")
    print("Mean score:", np.mean(valid_scores))
    print("Median score:", np.median(valid_scores))
    print("95th percentile:", np.percentile(valid_scores, 95))
    print("Maximum score:", np.max(valid_scores))
    print("Alert count:", np.sum(alerts))

print("\nDOMINANT FEATURE ANALYSIS:")

for name, (start, end) in periods.items():

    features = results["dominant_features"][start:end]
    signals = results["dominant_signals"][start:end]
    flags = results["anomaly_flags"][start:end]

    alert_features = features[flags]
    alert_signals = signals[flags]

    print(f"\n{name}")

    if len(alert_features) == 0:
        print("No alerts")
        continue

    print("Dominant feature counts:")

    for feature in np.unique(alert_features):
        count = np.sum(alert_features == feature)
        print(f"Feature {feature}: {count}")

    print("Dominant signal counts:")

    for signal in np.unique(alert_signals):
        count = np.sum(alert_signals == signal)
        print(f"{signal}: {count}")
