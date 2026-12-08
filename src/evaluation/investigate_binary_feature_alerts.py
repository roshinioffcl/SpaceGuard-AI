
import numpy as np
import pandas as pd
import ast

from src.detection.statistical_detector import detect_anomalies
from src.detection.statistical_signals import calculate_statistical_signals
from src.detection.calibration import normalize_signals


DATA_PATH = r"C:\Users\roshi\Downloads\archive\data\data"

train_data = np.load(DATA_PATH + r"\train\P-1.npy")
test_data = np.load(DATA_PATH + r"\test\P-1.npy")

events_df = pd.read_csv(
    "experiments/p1_statistical_events.csv"
)

labels_df = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

label_intervals = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

# Recreate the same validation split and detector configuration.
validation_data = train_data[int(len(train_data) * 0.8):]

results = detect_anomalies(
    validation_telemetry=validation_data,
    test_telemetry=test_data,
    window_size=30,
    percentile=99
)

# Calculate normalized validation signals for comparison.
validation_signals = calculate_statistical_signals(
    validation_data,
    window_size=30
)

validation_mean, _ = normalize_signals(
    validation_signals["mean_change"],
    results["mean_thresholds"]
)

validation_std, _ = normalize_signals(
    validation_signals["std_change"],
    results["std_thresholds"]
)

test_mean = results["normalized_mean_change"]
test_std = results["normalized_std_change"]


def is_labelled(event):
    return any(
        event["start"] <= end and event["end"] >= start
        for start, end in label_intervals
    )


def summarize(values):
    values = np.asarray(values, dtype=float)
    values = values[np.isfinite(values)]

    if len(values) == 0:
        return "No valid values"

    return (
        f"median={np.median(values):.3f}, "
        f"P95={np.percentile(values, 95):.3f}, "
        f"max={np.max(values):.3f}, "
        f">1={np.mean(values > 1):.1%}"
    )


for feature in [6, 21]:

    print("\n" + "=" * 75)
    print(f"FEATURE {feature}")
    print("=" * 75)

    print("\nVALIDATION REFERENCE")
    print("Mean change:", summarize(validation_mean[:, feature]))
    print("Std change:", summarize(validation_std[:, feature]))

    for category in ["label-overlapping", "unmatched"]:

        selected_events = events_df[
            (events_df["dominant_feature"] == feature)
        ]

        selected_events = selected_events[
            selected_events.apply(
                lambda event: (
                    is_labelled(event) ==
                    (category == "label-overlapping")
                ),
                axis=1
            )
        ]

        mean_values = []
        std_values = []

        for _, event in selected_events.iterrows():
            start = int(event["start"])
            end = int(event["end"]) + 1

            mean_values.extend(test_mean[start:end, feature])
            std_values.extend(test_std[start:end, feature])

        print(f"\n{category.upper()}")
        print("Events:", len(selected_events))
        print("Mean change:", summarize(mean_values))
        print("Std change:", summarize(std_values))

print("\nINVESTIGATION COMPLETE")
