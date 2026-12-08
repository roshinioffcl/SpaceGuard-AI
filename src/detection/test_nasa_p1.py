
import numpy as np
import pandas as pd
from pathlib import Path

from src.detection.detection_pipeline import run_detection_pipeline



# Dataset paths
DATA_PATH = Path.home() / "Downloads" / "archive" / "data" / "data"

TRAIN_PATH = DATA_PATH / "train" / "P-1.npy"
TEST_PATH = DATA_PATH / "test" / "P-1.npy"

OUTPUT_PATH = Path("experiments")
OUTPUT_PATH.mkdir(parents=True, exist_ok=True)


# 1. Load telemetry
train_data = np.load(TRAIN_PATH)
test_data = np.load(TEST_PATH)

print("Training telemetry:", train_data.shape)
print("Test telemetry:", test_data.shape)


# 2. Create chronological validation split
split_index = int(len(train_data) * 0.8)

validation_data = train_data[split_index:]

print("Validation telemetry:", validation_data.shape)


# 3. Run complete detection pipeline
pipeline = run_detection_pipeline(
    validation_telemetry=validation_data,
    test_telemetry=test_data,
    window_size=30,
    percentile=99,
    max_gap=0,
    min_duration=3
)

results = pipeline["detection_results"]
events = pipeline["events"]


# 4. Display detection summary
print("\n========== NASA P-1 DETECTION SUMMARY ==========")

print("Test observations:", len(test_data))
print("Detected points:", int(np.sum(results["anomaly_flags"])))
print("Detected events:", pipeline["event_count"])
print("Final alert threshold:", results["final_threshold"])


# 5. Display individual events
print("\n========== DETECTED EVENTS ==========")

for event_id, event in enumerate(events, start=1):

    print(f"\nEvent ID: {event_id}")
    print("Start:", event["start"])
    print("End:", event["end"])
    print("Duration:", event["duration"])
    print("Anomaly points:", event["anomaly_points"])

    print("Mean score:", event.get("mean_score", "N/A"))
    print("Maximum score:", event.get("max_score", "N/A"))

    print(
        "Dominant feature:",
        event.get("dominant_feature", "N/A")
    )

    print(
        "Dominant signal:",
        event.get("dominant_signal", "N/A")
    )

    print(
        "Mean contributing features:",
        event.get("mean_contributing_features", "N/A")
    )


# 6. Save detection results
np.save(
    OUTPUT_PATH / "p1_statistical_scores.npy",
    results["anomaly_scores"]
)

np.save(
    OUTPUT_PATH / "p1_statistical_flags.npy",
    results["anomaly_flags"]
)

pd.DataFrame(events).to_csv(
    OUTPUT_PATH / "p1_statistical_events.csv",
    index=False
)

print("\nResults saved successfully.")
