
import numpy as np

from src.detection.event_manager import (
    group_anomaly_events,
    check_recovery
)


# Example anomaly flags
flags = np.array([
    0, 0, 1, 1, 0, 1, 1,
    0, 0, 0, 1, 1, 1, 0, 0
])

events = group_anomaly_events(
    flags,
    max_gap=1,
    min_duration=3
)

print("DETECTED EVENTS")

for event in events:
    print(event)


# Example telemetry recovery
baseline = -1.0

telemetry = np.array([
    -1.0, -1.0, -1.0,
     0.5,  0.8,  1.0,
     0.7,  0.2,
    -1.0, -1.0, -1.0,
    -1.0, -1.0, -1.0
])

result = check_recovery(
    telemetry,
    event_end=7,
    baseline_mean=baseline,
    tolerance=0.05,
    confirmation_window=5
)

print("\nRECOVERY RESULT")
print(result)
