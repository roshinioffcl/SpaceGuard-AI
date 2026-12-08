
import numpy as np
import torch
import matplotlib.pyplot as plt

from lstm_model import TelemetryLSTM


# 1. Load unseen test telemetry
test_data = np.load(
    r"C:\Users\roshi\Downloads\archive\data\data\test\P-1.npy"
)

test_data = test_data.astype(np.float32)

# 2. Create test sequences
window_size = 30

X_test = []
y_test = []

for i in range(len(test_data) - window_size):
    X_test.append(test_data[i:i + window_size])
    y_test.append(test_data[i + window_size])

X_test = torch.tensor(np.asarray(X_test))
y_test = torch.tensor(np.asarray(y_test))

# 3. Load the trained model
model = TelemetryLSTM(
    input_size=25,
    hidden_size=64,
    output_size=25
)

model.load_state_dict(
    torch.load("experiments/p1_lstm.pth", map_location="cpu")
)

model.eval()

# 4. Generate predictions
with torch.no_grad():
    predictions = model(X_test)

# 5. Calculate prediction error per timestep
errors = torch.mean(
    (predictions - y_test) ** 2,
    dim=1
).numpy()

# 6. Save prediction errors
np.save("experiments/p1_test_errors.npy", errors)

# 7. Inspect results
print("Test data shape:", test_data.shape)
print("Predictions shape:", predictions.shape)
print("Errors shape:", errors.shape)

print("\nPrediction error statistics:")
print("Mean:", np.mean(errors))
print("Median:", np.median(errors))
print("95th percentile:", np.percentile(errors, 95))
print("Maximum:", np.max(errors))

print("\nPrediction errors saved successfully!")

# 8. Visualize prediction errors

anomaly_intervals = [
    (2149, 2349),
    (4536, 4844),
    (3539, 3779)
]

# Align errors with original test timesteps
timesteps = np.arange(window_size, len(test_data))

plt.figure(figsize=(16, 6))

plt.plot(
    timesteps,
    errors,
    label="Prediction Error",
    linewidth=0.8
)

# Highlight labelled anomaly intervals
for start, end in anomaly_intervals:

    plt.axvspan(
        start,
        end,
        color="red",
        alpha=0.2
    )

plt.title("P-1 Spacecraft Telemetry Prediction Errors")
plt.xlabel("Test Timestep")
plt.ylabel("Mean Squared Prediction Error")

plt.legend()
plt.grid(alpha=0.3)

plt.tight_layout()

plt.savefig(
    "experiments/p1_prediction_errors.png",
    dpi=150
)

plt.show()

print("Prediction error plot saved!")
