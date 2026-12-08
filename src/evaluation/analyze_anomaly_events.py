
from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt


# --------------------------------------------------
# 1. Paths and configuration
# --------------------------------------------------

PROJECT_ROOT = Path(__file__).resolve().parents[2]

DATA_ROOT = Path(
    r"C:\Users\roshi\Downloads\archive\data\data"
)

TEST_PATH = DATA_ROOT / "test" / "P-1.npy"

ERROR_PATH = (
    PROJECT_ROOT / "experiments" / "p1_test_errors.npy"
)

FEATURE_ERROR_PATH = (
    PROJECT_ROOT / "experiments" / "p1_feature_anomaly_scores.npy"
)

OUTPUT_PATH = PROJECT_ROOT / "experiments"

WINDOW_SIZE = 30

ANOMALY_INTERVALS = [
    (2149, 2349),
    (4536, 4844),
    (3539, 3779)
]


# --------------------------------------------------
# 2. Load telemetry and prediction errors
# --------------------------------------------------

test_data = np.load(TEST_PATH)
errors = np.load(ERROR_PATH)

print("Test data:", test_data.shape)
print("Prediction errors:", errors.shape)


# --------------------------------------------------
# 3. Calculate individual feature errors
# --------------------------------------------------

import sys
import torch

MODEL_FOLDER = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODEL_FOLDER))

from lstm_model import TelemetryLSTM

MODEL_PATH = PROJECT_ROOT / "experiments" / "p1_lstm.pth"

X = []
y = []

for i in range(len(test_data) - WINDOW_SIZE):

    X.append(test_data[i:i + WINDOW_SIZE])
    y.append(test_data[i + WINDOW_SIZE])

X = torch.tensor(np.array(X), dtype=torch.float32)
y = torch.tensor(np.array(y), dtype=torch.float32)

model = TelemetryLSTM(
    input_size=test_data.shape[1],
    hidden_size=64,
    output_size=test_data.shape[1]
)

model.load_state_dict(
    torch.load(MODEL_PATH, map_location="cpu")
)

model.eval()

with torch.no_grad():
    predictions = model(X)

feature_errors = (
    (predictions - y) ** 2
).numpy()


# --------------------------------------------------
# 4. Align errors with original timesteps
# --------------------------------------------------

timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(errors)
)


# --------------------------------------------------
# 5. Analyze each anomaly event
# --------------------------------------------------

print("\nEVENT-BY-EVENT ANALYSIS")
print("================================")

for event_number, (start, end) in enumerate(
    ANOMALY_INTERVALS, start=1
):

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    event_errors = errors[mask]
    event_feature_errors = feature_errors[mask]

    other_mask = ~mask

    other_errors = errors[other_mask]

    print(f"\nEVENT {event_number}")
    print("--------------------------------")

    print("Interval:", start, "-", end)
    print("Number of points:", len(event_errors))

    print("Mean prediction error:", event_errors.mean())
    print("Median prediction error:", np.median(event_errors))
    print("Maximum prediction error:", event_errors.max())

    print(
        "Mean error outside this event:",
        other_errors.mean()
    )

    print("\nTop 5 features by mean squared error:")

    feature_means = event_feature_errors.mean(axis=0)

    top_features = np.argsort(
        feature_means
    )[::-1][:5]

    for feature in top_features:

        print(
            f"Feature {feature}: "
            f"{feature_means[feature]:.8f}"
        )


# --------------------------------------------------
# 6. Compare event errors over time
# --------------------------------------------------

fig, axes = plt.subplots(
    3, 1,
    figsize=(15, 11)
)

for event_number, (start, end) in enumerate(
    ANOMALY_INTERVALS
):

    ax = axes[event_number]

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    ax.plot(
        timesteps[mask],
        errors[mask],
        linewidth=0.8
    )

    ax.set_title(
        f"Event {event_number + 1}: "
        f"Timesteps {start}–{end}"
    )

    ax.set_ylabel("Prediction MSE")
    ax.grid(alpha=0.3)

axes[-1].set_xlabel("Telemetry timestep")

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "p1_event_error_comparison.png"
)

plt.show()


# --------------------------------------------------
# 7. Feature-wise comparison across events
# --------------------------------------------------

feature_event_results = []

for event_number, (start, end) in enumerate(
    ANOMALY_INTERVALS, start=1
):

    mask = (
        (timesteps >= start) &
        (timesteps <= end)
    )

    event_means = feature_errors[mask].mean(axis=0)

    for feature in range(feature_errors.shape[1]):

        feature_event_results.append({
            "event": event_number,
            "feature": feature,
            "mean_error": event_means[feature]
        })


feature_event_df = pd.DataFrame(
    feature_event_results
)

feature_event_pivot = feature_event_df.pivot(
    index="feature",
    columns="event",
    values="mean_error"
)

print("\nFEATURE ERRORS ACROSS EVENTS")
print("--------------------------------")

print(feature_event_pivot.to_string())


# --------------------------------------------------
# 8. Save results
# --------------------------------------------------

feature_event_df.to_csv(
    OUTPUT_PATH / "p1_event_feature_errors.csv",
    index=False
)

print("\nEvent analysis completed!")
print("Results saved in experiments/")
