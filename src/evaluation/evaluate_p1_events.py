
import ast
import numpy as np
import pandas as pd


LABEL_PATH = "data/external/labeled_anomalies.csv"
EVENT_PATH = "experiments/p1_statistical_events.csv"
FLAGS_PATH = "experiments/p1_statistical_flags.npy"


# Load NASA labels
labels_df = pd.read_csv(LABEL_PATH)

p1_row = labels_df[
    labels_df["chan_id"] == "P-1"
].iloc[0]

anomaly_sequences = ast.literal_eval(
    p1_row["anomaly_sequences"]
)

# Load detector results
events_df = pd.read_csv(EVENT_PATH)
flags = np.load(FLAGS_PATH)


print("\n========== P-1 EVENT-LEVEL EVALUATION ==========")

matched_events = set()
total_labelled_points = 0
total_detected_labelled_points = 0

for event_number, (start, end) in enumerate(
    anomaly_sequences, start=1
):
    # Using inclusive label endpoints for this evaluation.
    label_points = end - start + 1

    labelled_flags = flags[start:end + 1]
    detected_points = int(np.sum(labelled_flags))

    total_labelled_points += label_points
    total_detected_labelled_points += detected_points

    overlapping = events_df[
        (events_df["start"] <= end) &
        (events_df["end"] >= start)
    ]

    for index in overlapping.index:
        matched_events.add(index)

    print(f"\nNASA Labelled Event {event_number}")
    print(f"Interval: {start}–{end}")
    print(f"Labelled points: {label_points}")
    print(f"Detected points: {detected_points}")
    print(
        f"Point coverage: "
        f"{detected_points / label_points:.2%}"
    )
    print(
        f"Overlapping detected events: {len(overlapping)}"
    )

unmatched_events = len(events_df) - len(matched_events)

print("\n========== OVERALL RESULTS ==========")

print("NASA labelled intervals:", len(anomaly_sequences))
print("Detected events:", len(events_df))
print("Matched detected events:", len(matched_events))
print("Unmatched detected events:", unmatched_events)

print(
    "Overall labelled-point coverage:",
    f"{total_detected_labelled_points / total_labelled_points:.2%}"
)
