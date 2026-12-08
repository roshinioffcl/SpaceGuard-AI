
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

train_data = np.load(DATA_PATH / "train" / "P-1.npy")
test_data = np.load(DATA_PATH / "test" / "P-1.npy")

events_df = pd.read_csv(
    "experiments/p1_statistical_events.csv"
)

labels_df = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

label_intervals = eval(p1_row["anomaly_sequences"])

# Use the same chronological validation split as our detector.
validation_data = train_data[int(len(train_data) * 0.8):]


def is_labelled(event):
    return any(
        event["start"] <= end and event["end"] >= start
        for start, end in label_intervals
    )


def activation_rate(values):
    return float(np.mean(values))


def transition_rate(values):
    if len(values) < 2:
        return 0.0

    return float(np.mean(np.diff(values) != 0))


def describe(values):
    values = np.asarray(values, dtype=float)

    return (
        f"median={np.median(values):.3f}, "
        f"P95={np.percentile(values, 95):.3f}, "
        f"max={np.max(values):.3f}"
    )


WINDOW_SIZE = 30

for feature in [6, 21]:

    print("\n" + "=" * 75)
    print(f"FEATURE {feature}: RAW ACTIVATION PATTERNS")
    print("=" * 75)

    validation_feature = validation_data[:, feature]

    # Calculate activation and transition rates over
    # every 30-observation validation window.
    validation_activation = []
    validation_transitions = []

    for i in range(WINDOW_SIZE, len(validation_feature) + 1):
        window = validation_feature[i - WINDOW_SIZE:i]

        validation_activation.append(
            activation_rate(window)
        )

        validation_transitions.append(
            transition_rate(window)
        )

    print("\nVALIDATION REFERENCE")
    print(
        "Activation rate:",
        describe(validation_activation)
    )
    print(
        "Transition rate:",
        describe(validation_transitions)
    )

    records = []

    for _, event in events_df.iterrows():

        if int(event["dominant_feature"]) != feature:
            continue

        start = int(event["start"])
        end = int(event["end"])

        before = test_data[
            max(0, start - WINDOW_SIZE):start, feature
        ]

        during = test_data[
            start:end + 1, feature
        ]

        after = test_data[
            end + 1:min(len(test_data), end + 1 + WINDOW_SIZE),
            feature
        ]

        records.append({
            "category": (
                "label-overlapping"
                if is_labelled(event)
                else "unmatched"
            ),
            "start": start,
            "end": end,
            "duration": len(during),
            "before_activation": activation_rate(before),
            "during_activation": activation_rate(during),
            "after_activation": activation_rate(after),
            "before_transitions": transition_rate(before),
            "during_transitions": transition_rate(during),
            "after_transitions": transition_rate(after),
        })

    results = pd.DataFrame(records)

    for category in ["label-overlapping", "unmatched"]:

        group = results[
            results["category"] == category
        ]

        print(f"\n{category.upper()}")
        print("Events:", len(group))

        if group.empty:
            continue

        for column in [
            "before_activation",
            "during_activation",
            "after_activation",
            "before_transitions",
            "during_transitions",
            "after_transitions",
        ]:
            print(
                f"Average {column}: "
                f"{group[column].mean():.4f}"
            )

        print("\nIndividual events:")
        print(
            group[
                [
                    "start",
                    "end",
                    "before_activation",
                    "during_activation",
                    "after_activation",
                ]
            ].round(3).to_string(index=False)
        )

print("\nACTIVATION PATTERN ANALYSIS COMPLETE")
