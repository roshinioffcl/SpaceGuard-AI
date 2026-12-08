
import ast
import numpy as np
import pandas as pd

LABEL_PATH = "data/external/labeled_anomalies.csv"
EVENT_PATH = "experiments/p1_statistical_events.csv"

labels_df = pd.read_csv(LABEL_PATH)
events_df = pd.read_csv(EVENT_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

anomaly_sequences = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

# Classify events according to overlap with NASA labels.
def find_matching_labels(event):
    matches = []

    for label_id, (start, end) in enumerate(
        anomaly_sequences, start=1
    ):
        if event["start"] <= end and event["end"] >= start:
            matches.append(label_id)

    return matches


events_df["matching_labels"] = events_df.apply(
    find_matching_labels,
    axis=1
)

events_df["category"] = events_df[
    "matching_labels"
].apply(
    lambda matches: (
        "label-overlapping" if matches
        else "unmatched"
    )
)

print("\n========== EVENT QUALITY ANALYSIS ==========")

for category, group in events_df.groupby("category"):

    print(f"\nCATEGORY: {category.upper()}")
    print("-" * 55)

    print("Number of events:", len(group))

    for column in [
        "duration",
        "anomaly_points",
        "mean_score",
        "max_score",
        "mean_contributing_features"
    ]:
        if column in group.columns:
            print(
                f"Average {column}: "
                f"{group[column].mean():.4f}"
            )

    if "dominant_feature" in group.columns:
        print("\nDominant feature frequency:")
        print(
            group["dominant_feature"]
            .value_counts()
            .to_string()
        )

    if "dominant_signal" in group.columns:
        print("\nDominant signal frequency:")
        print(
            group["dominant_signal"]
            .value_counts()
            .to_string()
        )

print("\n========== EVENT QUALITY ANALYSIS COMPLETE ==========")
