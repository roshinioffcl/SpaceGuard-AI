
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

ERROR_PATH = PROJECT_ROOT / "experiments" / "p1_test_errors.npy"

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

print("Test telemetry shape:", test_data.shape)
print("Prediction errors shape:", errors.shape)


# --------------------------------------------------
# 3. Recalculate individual feature errors
# --------------------------------------------------

# The previous model predicts all 25 features.
# Here we calculate the error for each feature separately.

# Load the trained model
import sys

MODEL_FOLDER = PROJECT_ROOT / "src" / "models"
sys.path.insert(0, str(MODEL_FOLDER))

import torch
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

# Shape: (timesteps, features)
feature_errors = ((predictions - y) ** 2).numpy()

print("\nFeature error matrix:", feature_errors.shape)


# --------------------------------------------------
# 4. Create aligned anomaly labels
# --------------------------------------------------

timesteps = np.arange(
    WINDOW_SIZE,
    WINDOW_SIZE + len(errors)
)

actual_anomalies = np.zeros(len(errors), dtype=bool)

for start, end in ANOMALY_INTERVALS:
    actual_anomalies |= (
        (timesteps >= start) &
        (timesteps <= end)
    )

print("\nLabelled anomaly points:", actual_anomalies.sum())


# --------------------------------------------------
# 5. Smooth prediction errors
# --------------------------------------------------

def moving_average(values, window=10):
    kernel = np.ones(window) / window

    return np.convolve(
        values,
        kernel,
        mode="same"
    )


smoothed_errors = moving_average(errors, window=10)


# --------------------------------------------------
# 6. Compare raw and smoothed errors
# --------------------------------------------------

print("\nRAW VS SMOOTHED ERROR")
print("--------------------------------")

for name, values in [
    ("Raw", errors),
    ("Smoothed", smoothed_errors)
]:

    anomaly_mean = values[actual_anomalies].mean()
    other_mean = values[~actual_anomalies].mean()

    print(f"\n{name} errors")
    print("Anomaly mean:", anomaly_mean)
    print("Other mean:", other_mean)
    print("Mean ratio:", anomaly_mean / (other_mean + 1e-10))


# --------------------------------------------------
# 7. Compare individual feature errors
# --------------------------------------------------

feature_results = []

for feature_index in range(feature_errors.shape[1]):

    anomaly_mean = feature_errors[
        actual_anomalies, feature_index
    ].mean()

    other_mean = feature_errors[
        ~actual_anomalies, feature_index
    ].mean()

    ratio = anomaly_mean / (other_mean + 1e-10)

    feature_results.append({
        "feature": feature_index,
        "anomaly_mean_error": anomaly_mean,
        "other_mean_error": other_mean,
        "error_ratio": ratio
    })


feature_df = pd.DataFrame(feature_results)

feature_df = feature_df.sort_values(
    "error_ratio",
    ascending=False
)

print("\nFEATURE ERROR COMPARISON")
print("--------------------------------")

print(feature_df.to_string(index=False))


# --------------------------------------------------
# 8. Plot raw and smoothed errors
# --------------------------------------------------

fig, axes = plt.subplots(
    2, 1,
    figsize=(16, 9),
    sharex=True
)

axes[0].plot(timesteps, errors, linewidth=0.6)
axes[0].set_title("Raw Prediction Errors")
axes[0].set_ylabel("MSE")

axes[1].plot(timesteps, smoothed_errors, linewidth=1)
axes[1].set_title("Smoothed Prediction Errors")
axes[1].set_ylabel("Moving Average MSE")
axes[1].set_xlabel("Telemetry Timestep")

for ax in axes:
    for start, end in ANOMALY_INTERVALS:
        ax.axvspan(
            start,
            end,
            color="red",
            alpha=0.2
        )

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "p1_error_comparison.png"
)

plt.show()


# --------------------------------------------------
# 9. Plot feature error ratios
# --------------------------------------------------

plt.figure(figsize=(13, 5))

plt.bar(
    feature_df["feature"].astype(str),
    feature_df["error_ratio"]
)

plt.axhline(
    1,
    linestyle="--",
    label="Equal average error"
)

plt.title("Feature-wise Anomaly / Other Error Ratio")
plt.xlabel("Feature Index")
plt.ylabel("Error Ratio")
plt.legend()

plt.tight_layout()

plt.savefig(
    OUTPUT_PATH / "p1_feature_error_ratios.png"
)

plt.show()


print("\nAnalysis completed!")
