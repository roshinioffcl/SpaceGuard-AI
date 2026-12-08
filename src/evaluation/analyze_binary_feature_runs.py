
import ast
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

labels = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(p1["anomaly_sequences"])

validation = train[int(len(train) * 0.8):]


def make_label_mask(length):
    mask = np.zeros(length, dtype=bool)

    for start, end in intervals:
        mask[start:end + 1] = True

    return mask


label_mask = make_label_mask(len(test))


def get_runs(values, target):
    positions = np.flatnonzero(values == target)

    if len(positions) == 0:
        return []

    breaks = np.where(np.diff(positions) > 1)[0]

    starts = np.r_[positions[0], positions[breaks + 1]]
    ends = np.r_[positions[breaks], positions[-1]]

    return (ends - starts + 1).tolist()


def analyze_sequence(name, values):

    values = np.asarray(values)

    active_runs = get_runs(values, 1)
    inactive_runs = get_runs(values, 0)

    transitions = np.sum(np.diff(values) != 0)

    active_positions = np.flatnonzero(values == 1)
    active_gaps = np.diff(active_positions)

    print(f"\n{name}")
    print("-" * 50)

    print("Observations:", len(values))
    print("Active observations:", int(np.sum(values)))
    print("Activation rate:", round(np.mean(values), 4))
    print("Transitions:", int(transitions))

    print(
        "Active runs:",
        len(active_runs),
        "| Median length:",
        round(np.median(active_runs), 2) if active_runs else 0,
        "| Maximum length:",
        max(active_runs) if active_runs else 0
    )

    print(
        "Inactive runs:",
        len(inactive_runs),
        "| Median length:",
        round(np.median(inactive_runs), 2) if inactive_runs else 0,
        "| Maximum length:",
        max(inactive_runs) if inactive_runs else 0
    )

    if len(active_gaps) > 0:
        print(
            "Gap between active observations:",
            "Median =", round(np.median(active_gaps), 2),
            "| P90 =", round(np.percentile(active_gaps, 90), 2)
        )


for feature in [6, 21]:

    print("\n" + "=" * 70)
    print(f"FEATURE {feature}: ACTIVATION RUN ANALYSIS")
    print("=" * 70)

    analyze_sequence(
        "TRAINING",
        train[:, feature]
    )

    analyze_sequence(
        "VALIDATION",
        validation[:, feature]
    )

    analyze_sequence(
        "TEST - ALL",
        test[:, feature]
    )

    analyze_sequence(
        "TEST - NASA LABELLED",
        test[label_mask, feature]
    )

    analyze_sequence(
        "TEST - UNLABELLED",
        test[~label_mask, feature]
    )

print("\nBINARY FEATURE RUN ANALYSIS COMPLETE")
