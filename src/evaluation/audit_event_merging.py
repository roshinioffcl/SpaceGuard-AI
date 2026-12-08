
import pandas as pd

PATH = "experiments/all_channel_event_matches_gap10.csv"

df = pd.read_csv(PATH)

# One row per detected event, even if it overlaps multiple labels.
event_groups = (
    df.groupby(["channel", "event_index"])
    .agg(
        label_count=("label_index", "nunique"),
        labels=("label_index", lambda x: sorted(set(x))),
        event_start=("event_start", "first"),
        event_end=("event_end", "first"),
        duration=("event_duration", "first"),
        anomaly_points=("anomaly_points", "first"),
        event_density=("event_density", "first"),
    )
    .reset_index()
)

merged_events = event_groups[event_groups["label_count"] > 1]

print("========== EVENT MERGING AUDIT ==========")

print(f"\nTotal matched detected events: {len(event_groups)}")
print(f"Events overlapping multiple labelled intervals: {len(merged_events)}")
print(
    "Events overlapping exactly one labelled interval:",
    len(event_groups) - len(merged_events)
)

print("\nEVENT DURATION SUMMARY")
print(event_groups["duration"].describe())

print("\nEVENT DENSITY SUMMARY")
print(event_groups["event_density"].describe())

print("\nLONGEST MATCHED EVENTS")
print(
    event_groups.sort_values("duration", ascending=False)
    [["channel", "event_start", "event_end", "duration",
      "anomaly_points", "event_density", "label_count"]]
    .head(10)
    .to_string(index=False)
)

print("\nLOWEST-DENSITY LONG EVENTS (duration >= 100)")
long_events = event_groups[event_groups["duration"] >= 100]

print(
    long_events.sort_values("event_density")
    [["channel", "event_start", "event_end", "duration",
      "anomaly_points", "event_density"]]
    .head(10)
    .to_string(index=False)
)

print("\n========== AUDIT COMPLETE ==========")
