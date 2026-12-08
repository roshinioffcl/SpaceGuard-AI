
import ast
import numpy as np
import pandas as pd
from pathlib import Path

DATA_PATH = (
    Path.home() / "Downloads" / "archive" / "data" / "data"
)

test = np.load(DATA_PATH / "test" / "P-1.npy")

events = pd.read_csv(
    "experiments/p1_statistical_events.csv"
)

labels = pd.read_csv(
    "data/external/labeled_anomalies.csv"
)

p1 = labels[labels["chan_id"] == "P-1"].iloc[0]

intervals = ast.literal_eval(p1["anomaly_sequences"])

FEATURES = [0, 6, 21]
WINDOW = 30


def is_labelled(start, end):
    return any(
        start <= label_end and end >= label_start
        for label_start, label_end in intervals
    )


def calculate_stats(values, feature):

    values = np.asarray(values, dtype=float)

    if len(values) == 0:
        return {}

    stats = {
        "mean": float(np.mean(values)),
        "std": float(np.std(values)),
    }

    if feature in [6, 21]:
        stats["activation"] = float(np.mean(values))

        stats["transitions"] = (
            float(np.mean(np.diff(values) != 0))
            if len(values) > 1 else 0.0
        )

    else:
        stats["mean_abs_change"] = (
            float(np.mean(np.abs(np.diff(values))))
            if len(values) > 1 else 0.0
        )

    return stats


records = []

for _, event in events.iterrows():

    start = int(event["start"])
    end = int(event["end"])

    before_start = max(0, start - WINDOW)
    after_end = min(len(test), end + 1 + WINDOW)

    before = test[before_start:start]
    during = test[start:end + 1]
    after = test[end + 1:after_end]

    record = {
        "start": start,
        "end": end,
        "duration": len(during),
        "category": (
            "label-overlapping"
            if is_labelled(start, end)
            else "unmatched"
        ),
        "mean_score": event.get("mean_score", np.nan),
    }

    for feature in FEATURES:

        before_stats = calculate_stats(
            before[:, feature], feature
        )

        during_stats = calculate_stats(
            during[:, feature], feature
        )

        after_stats = calculate_stats(
            after[:, feature], feature
        )

        for period, stats in [
            ("before", before_stats),
            ("during", during_stats),
            ("after", after_stats),
        ]:

            for metric, value in stats.items():
                record[
                    f"f{feature}_{period}_{metric}"
                ] = value

        if feature in [6, 21]:
            record[
                f"f{feature}_activation_change"
            ] = (
                during_stats["activation"]
                - before_stats["activation"]
            )

        else:
            record[
                f"f{feature}_mean_shift"
            ] = (
                during_stats["mean"]
                - before_stats["mean"]
            )

            record[
                f"f{feature}_std_change"
            ] = (
                during_stats["std"]
                - before_stats["std"]
            )

    records.append(record)


results = pd.DataFrame(records)

output_path = Path(
    "experiments/p1_event_feature_comparison.csv"
)

results.to_csv(output_path, index=False)

print("\n========== COMBINED FEATURE ANALYSIS ==========")

print("Total events:", len(results))
print(
    "Label-overlapping:",
    (results["category"] == "label-overlapping").sum()
)
print(
    "Unmatched:",
    (results["category"] == "unmatched").sum()
)

metrics = [
    "f0_during_mean",
    "f0_during_std",
    "f0_mean_shift",
    "f0_std_change",
    "f6_during_activation",
    "f6_activation_change",
    "f21_during_activation",
    "f21_activation_change",
]

for category, group in results.groupby("category"):

    print(f"\n{category.upper()}")
    print("-" * 55)

    for metric in metrics:
        print(
            f"{metric}: "
            f"{group[metric].mean():.5f}"
        )

print("\n========== ANALYSIS COMPLETE ==========")
print("Saved:", output_path)
