
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

test = np.load(DATA_PATH / "test" / "P-1.npy")

labels = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

import ast
intervals = ast.literal_eval(p1["anomaly_sequences"])

WINDOW = 100
FEATURES = [6, 21]


def summarize(values):
    values = np.asarray(values)

    active_positions = np.flatnonzero(values == 1)

    if len(active_positions) > 1:
        gaps = np.diff(active_positions)
        median_gap = np.median(gaps)
    else:
        median_gap = np.nan

    transitions = (
        np.mean(np.diff(values) != 0)
        if len(values) > 1 else 0
    )

    return {
        "activation_rate": np.mean(values),
        "transitions_per_step": transitions,
        "active_count": int(np.sum(values)),
        "median_active_gap": median_gap
    }


print("\n========== EVENT PERIOD COMPARISON ==========")

for event_number, (start, end) in enumerate(intervals, 1):

    print(f"\nNASA EVENT {event_number}: {start}-{end}")

    periods = {
        "BEFORE": test[max(0, start-WINDOW):start],
        "DURING": test[start:end+1],
        "AFTER": test[end+1:min(len(test), end+1+WINDOW)]
    }

    for period_name, data in periods.items():

        print(f"\n{period_name}")

        for feature in FEATURES:
            stats = summarize(data[:, feature])

            print(
                f"Feature {feature}: "
                f"activation={stats['activation_rate']:.4f}, "
                f"transitions={stats['transitions_per_step']:.4f}, "
                f"active_count={stats['active_count']}, "
                f"median_gap={stats['median_active_gap']}"
            )


print("\n========== UNMATCHED REGION REFERENCE ==========")

# Compare non-labelled 100-point windows.
label_mask = np.zeros(len(test), dtype=bool)

for start, end in intervals:
    label_mask[start:end+1] = True

for feature in FEATURES:

    activation_rates = []
    transition_rates = []

    for start in range(0, len(test)-WINDOW+1, WINDOW):

        end = start + WINDOW

        if np.any(label_mask[start:end]):
            continue

        values = test[start:end, feature]

        stats = summarize(values)

        activation_rates.append(stats["activation_rate"])
        transition_rates.append(stats["transitions_per_step"])

    print(f"\nFeature {feature}")

    print(
        "Unlabelled-window activation rate:",
        f"median={np.median(activation_rates):.4f},",
        f"P95={np.percentile(activation_rates, 95):.4f}"
    )

    print(
        "Unlabelled-window transition rate:",
        f"median={np.median(transition_rates):.4f},",
        f"P95={np.percentile(transition_rates, 95):.4f}"
    )

print("\nEVENT PERIOD COMPARISON COMPLETE")
