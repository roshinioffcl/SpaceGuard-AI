
import ast
import pandas as pd

LABEL_PATH = "data/external/labeled_anomalies.csv"
EVENT_PATH = "experiments/all_channel_event_matches_gap10.csv"

labels = pd.read_csv(LABEL_PATH)
events = pd.read_csv(EVENT_PATH)

channels = ["A-9", "P-14", "D-3", "D-4", "A-8", "P-10"]

print("========== LONG EVENT LABEL INSPECTION ==========")

for channel in channels:
    print(f"\n{'=' * 15} {channel} {'=' * 15}")

    channel_labels = labels[labels["chan_id"] == channel]

    if channel_labels.empty:
        print("No NASA label found.")
        continue

    for _, row in channel_labels.iterrows():
        intervals = ast.literal_eval(row["anomaly_sequences"])
        print("NASA labelled intervals:", intervals)

    channel_events = events[events["channel"] == channel]

    event_groups = (
        channel_events.groupby("event_index")
        .agg(
            event_start=("event_start", "first"),
            event_end=("event_end", "first"),
            duration=("event_duration", "first"),
            anomaly_points=("anomaly_points", "first"),
            density=("event_density", "first"),
            label_start=("label_start", "first"),
            label_end=("label_end", "first"),
        )
        .reset_index()
    )

    print("\nDetected events overlapping NASA labels:")

    print(
        event_groups[
            ["event_start", "event_end", "duration",
             "anomaly_points", "density", "label_start", "label_end"]
        ].to_string(index=False)
    )

print("\n========== INSPECTION COMPLETE ==========")
