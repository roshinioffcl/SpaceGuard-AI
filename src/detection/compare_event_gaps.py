
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))

from detection_pipeline import run_detection_pipeline
from event_manager import group_anomaly_events


DATA_PATH = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

train = np.load(DATA_PATH / "train" / "P-1.npy")
test = np.load(DATA_PATH / "test" / "P-1.npy")

validation_size = int(len(train) * 0.20)
validation = train[-validation_size:]

# Run the detector once.
results = run_detection_pipeline(
    validation,
    test,
    window_size=30,
    percentile=99,
    max_gap=0,
    min_duration=3
)

detection = results["detection_results"]

# Re-group the exact same predictions using different gap settings.
for gap in [0, 3, 5, 10]:

    events = group_anomaly_events(
        detection["anomaly_flags"],
        detection["anomaly_scores"],
        detection["dominant_features"],
        detection["dominant_signals"],
        detection["contributing_features"],
        max_gap=gap,
        min_duration=3
    )

    print(f"\n========== MAX GAP: {gap} ==========")
    print("Number of events:", len(events))

    for start, end in [
        (2149, 2349),
        (3539, 3779),
        (4536, 4844)
    ]:
        overlapping = [
            event for event in events
            if event["start"] <= end
            and event["end"] >= start
        ]

        print(
            f"NASA interval {start}-{end}: "
            f"{len(overlapping)} overlapping events"
        )

    print("\nFirst 10 events:")

    for event in events[:10]:
        print(
            f"Event {event['event_id']}: "
            f"{event['start']}-{event['end']} "
            f"(duration={event['duration']}, "
            f"alerts={event['alert_points']})"
        )
