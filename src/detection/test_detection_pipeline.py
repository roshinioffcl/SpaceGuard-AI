
import numpy as np

from detection_pipeline import run_detection_pipeline


rng = np.random.default_rng(42)

# Validation telemetry: 500 normal synthetic observations.
validation_telemetry = rng.normal(
    loc=0,
    scale=1,
    size=(500, 4)
)

# Test telemetry: 300 observations.
test_telemetry = rng.normal(
    loc=0,
    scale=1,
    size=(300, 4)
)

# Artificial level shift in Feature 1.
test_telemetry[150:220, 1] += 6

# Artificial variability increase in Feature 2.
test_telemetry[150:220, 2] *= 4


pipeline = run_detection_pipeline(
    validation_telemetry=validation_telemetry,
    test_telemetry=test_telemetry,
    window_size=30,
    percentile=99,
    max_gap=0,
    min_duration=3
)


results = pipeline["detection_results"]
events = pipeline["events"]

print("\n========== PIPELINE SUMMARY ==========")

print("Telemetry points:", len(test_telemetry))
print("Detected points:", np.sum(results["anomaly_flags"]))
print("Detected events:", pipeline["event_count"])

print("\n========== ANOMALY EVENTS ==========")

for event in events:
    print("\nEvent ID:", event["event_id"])
    print("Start:", event["start"])
    print("End:", event["end"])
    print("Duration:", event["duration"])
    print("Alert points:", event["alert_points"])
    print("Peak score:", round(event["peak_score"], 3))
    print("Peak timestep:", event["peak_timestep"])
    print("Dominant feature:", event["dominant_feature"])
    print("Dominant signal:", event["dominant_signal"])

print("\n========== EVENT RELATIONSHIP ANALYSIS ==========")

for i in range(len(events) - 1):

    current_event = events[i]
    next_event = events[i + 1]

    gap = next_event["start"] - current_event["end"] - 1

    print(f"\nBetween Event {current_event['event_id']} "
          f"and Event {next_event['event_id']}")

    print("Gap:", gap, "points")

    if gap <= 5:
        print("Interpretation: Closely spaced events")
    else:
        print("Interpretation: Separated events")
